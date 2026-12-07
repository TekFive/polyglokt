package org.tekfive.polyglot.openrouter

import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatProvider
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ChatResponse
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.ContentSource
import org.tekfive.polyglot.EmbeddingProvider
import org.tekfive.polyglot.EmbeddingRequest
import org.tekfive.polyglot.EmbeddingResponse
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.ModelArchitecture
import org.tekfive.polyglot.ModelCatalogProvider
import org.tekfive.polyglot.ModelPricing
import org.tekfive.polyglot.ModelTopProvider
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ProviderModelInfo
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.openaicompatible.OpenAiCompatibleProvider
import java.math.BigDecimal

/**
 * First-class OpenRouter adapter supporting OpenRouter's provider routing policies, PDF file parsing,
 * multi-turn reasoning detail preservation, web search plugin & citations, embeddings, and the full
 * `/api/v1/models` metadata & pricing catalog.
 */
class OpenRouterProvider(
    private val config: OpenRouterConfig,
) : ChatProvider, EmbeddingProvider, ModelCatalogProvider, AutoCloseable {
    private val delegate = OpenRouterCompatibleDelegate(config)

    override val id: ProviderId = ID
    override val capabilities: Set<Capability> = CAPABILITIES

    override suspend fun complete(request: ChatRequest): ChatResponse = delegate.complete(request)

    override fun stream(request: ChatRequest): Flow<StreamEvent> = delegate.stream(request)

    override suspend fun embed(request: EmbeddingRequest): EmbeddingResponse = delegate.embed(request)

    override suspend fun listModels(): List<ProviderModelInfo> = delegate.listModels()

    override fun close() = delegate.close()

    companion object {
        val ID = ProviderId("openrouter")
        const val BASE_URL = "https://openrouter.ai/api/v1"
        const val REASONING_DETAILS_TYPE = "reasoning_details"

        val CAPABILITIES = setOf(
            Capability.CHAT,
            Capability.STREAMING,
            Capability.STREAMING_TOOL_CALLS,
            Capability.TOOLS,
            Capability.STRUCTURED_OUTPUT,
            Capability.JSON_OUTPUT,
            Capability.REASONING,
            Capability.IMAGE_INPUT,
            Capability.DOCUMENT_INPUT,
            Capability.AUDIO_INPUT,
            Capability.WEB_SEARCH,
            Capability.EMBEDDINGS,
            Capability.MODEL_CATALOG,
        )
    }
}

private class OpenRouterCompatibleDelegate(
    private val config: OpenRouterConfig,
) : OpenAiCompatibleProvider(
    id = OpenRouterProvider.ID,
    tokenProvider = config.tokenProvider,
    baseUrl = config.baseUrl,
    client = config.httpClient,
    extraHeaders = buildMap {
        putAll(config.extraHeaders)
        config.appUrl?.let { if (keys.none { k -> k.equals("HTTP-Referer", ignoreCase = true) }) put("HTTP-Referer", it) }
        config.appName?.let {
            if (keys.none { k -> k.equals("X-Title", ignoreCase = true) }) put("X-Title", it)
            if (keys.none { k -> k.equals("X-OpenRouter-Title", ignoreCase = true) }) put("X-OpenRouter-Title", it)
        }
    },
    capabilities = OpenRouterProvider.CAPABILITIES,
) {
    override fun writeWebSearch(builder: JsonObjectBuilder, request: ChatRequest) {
        // OpenRouter handles web search via the `plugins` array (`{"id": "web", ...}`), not xAI `search_parameters`.
    }

    override fun writeReasoning(builder: JsonObjectBuilder, request: ChatRequest) {
        val effort = request.options.reasoningEffort ?: return
        if ("reasoning" !in request.providerOptions) {
            builder.putJsonObject("reasoning") {
                put("effort", effort.name.lowercase())
            }
        }
    }

    override fun customizeChatBody(builder: JsonObjectBuilder, request: ChatRequest, stream: Boolean) {
        val providerBlock = resolveProviderRouting(request)
        if (providerBlock.isNotEmpty()) {
            builder.put("provider", JsonObject(providerBlock))
        }

        val plugins = resolvePlugins(request, providerBlock)
        if (plugins.isNotEmpty()) {
            builder.put("plugins", JsonArray(plugins))
        }

        if (request.webSearch != null && "web_search_options" !in request.providerOptions) {
            config.webSearchEngine?.searchContextSize?.let { contextSize ->
                builder.putJsonObject("web_search_options") {
                    put("search_context_size", contextSize)
                }
            }
        }

        if (config.transforms.isNotEmpty() && "transforms" !in request.providerOptions) {
            builder.putJsonArray("transforms") { config.transforms.forEach { add(JsonPrimitive(it)) } }
        }
        if (config.models.isNotEmpty() && "models" !in request.providerOptions) {
            builder.putJsonArray("models") { config.models.forEach { add(JsonPrimitive(it)) } }
        }
        if (config.route != null && "route" !in request.providerOptions) {
            builder.put("route", config.route)
        }
        if (config.user != null && "user" !in request.providerOptions) {
            builder.put("user", config.user)
        }
    }

    override fun applyProviderOptions(builder: JsonObjectBuilder, request: ChatRequest) {
        request.providerOptions.forEach { (key, value) ->
            if (key != "provider" && key != "plugins") {
                builder.put(key, value)
            }
        }
    }

    override fun documentPart(source: ContentSource): JsonObject = buildJsonObject {
        put("type", "file")
        putJsonObject("file") {
            put("filename", documentFilename(source))
            put("file_data", documentFileData(source))
        }
    }

    override fun hasReplayableProviderData(message: Message): Boolean =
        message.content.any { it.isOpenRouterReasoningDetails() }

    override fun customizeSerializedMessage(builder: JsonObjectBuilder, message: Message) {
        val reasoningParts = message.content
            .filterIsInstance<ContentPart.ProviderData>()
            .filter { it.isOpenRouterReasoningDetails() }
        if (reasoningParts.isEmpty()) return

        val details = buildJsonArray {
            reasoningParts.forEach { part ->
                when (val data = part.data) {
                    is JsonArray -> data.forEach(::add)
                    is JsonNull -> Unit
                    else -> add(data)
                }
            }
        }
        if (details.isNotEmpty()) {
            builder.put("reasoning_details", details)
        }
    }

    override fun extractMessageContentParts(message: JsonObject): List<ContentPart> {
        val details = message["reasoning_details"]?.takeUnless { it is JsonNull } as? JsonArray
            ?: return emptyList()
        if (details.isEmpty()) return emptyList()
        return listOf(ContentPart.ProviderData(OpenRouterProvider.ID, OpenRouterProvider.REASONING_DETAILS_TYPE, details))
    }

    override fun extractResponseMetadata(root: JsonObject, target: MutableMap<String, String>) {
        root["provider"]?.takeUnless { it is JsonNull }?.jsonPrimitive?.contentOrNull
            ?.takeIf { it.isNotBlank() }
            ?.let { target["upstreamProvider"] = it }
        val usage = root["usage"]?.takeUnless { it is JsonNull } as? JsonObject
        val cost = usage?.get("cost")?.takeUnless { it is JsonNull } as? JsonPrimitive
        cost?.contentOrNull?.takeIf { it.isNotBlank() }?.let { target["costUsd"] = it }
    }

    override fun createStreamState(): StreamHookState = ReasoningDetailsStreamState()

    override fun parseModelsResponse(root: JsonObject): List<ProviderModelInfo> {
        val data = root["data"]?.takeUnless { it is JsonNull }?.jsonArray.orEmpty()
        return data.mapNotNull { element ->
            val obj = element as? JsonObject ?: return@mapNotNull null
            parseOpenRouterModel(obj)
        }
    }

    private fun resolveProviderRouting(request: ChatRequest): Map<String, JsonElement> {
        val merged = linkedMapOf<String, JsonElement>()
        config.routing?.let { merged.putAll(it.toJsonMap()) }

        val requestProviderOverride = request.providerOptions["provider"]?.takeUnless { it is JsonNull } as? JsonObject
        val needsStrictParameters = request.tools.isNotEmpty() ||
            request.responseFormat != ResponseFormat.Text ||
            request.options.reasoningEffort != null
        if (config.routing?.requireParameters == null &&
            (requestProviderOverride == null || "require_parameters" !in requestProviderOverride) &&
            needsStrictParameters
        ) {
            merged["require_parameters"] = JsonPrimitive(true)
        }

        requestProviderOverride?.forEach { (key, value) -> merged[key] = value }
        return merged
    }

    private fun resolvePlugins(request: ChatRequest, effectiveRouting: Map<String, JsonElement>): List<JsonElement> {
        val result = mutableListOf<JsonElement>()
        val existingIds = mutableSetOf<String>()
        val callerPlugins = request.providerOptions["plugins"]?.takeUnless { it is JsonNull } as? JsonArray
        callerPlugins?.forEach { plugin ->
            result += plugin
            (plugin as? JsonObject)?.get("id")?.jsonPrimitive?.contentOrNull?.let(existingIds::add)
        }

        val hasDocuments = request.messages.any { msg -> msg.content.any { it is ContentPart.Document } }
        if (hasDocuments && "file-parser" !in existingIds) {
            val effectiveZdr = effectiveRouting["zdr"]?.jsonPrimitive?.booleanOrNull == true
            val effectiveDenyCollection = effectiveRouting["data_collection"]?.jsonPrimitive?.contentOrNull ==
                OpenRouterDataCollection.DENY.wireValue
            val engine = config.pdfEngine
                ?: if (effectiveZdr || effectiveDenyCollection) OpenRouterPdfEngine.NATIVE else null
            if (engine != null) {
                result += buildJsonObject {
                    put("id", "file-parser")
                    putJsonObject("pdf") {
                        put("engine", engine.wireValue)
                    }
                }
                existingIds += "file-parser"
            }
        }

        val webSearch = request.webSearch
        if (webSearch != null && "web" !in existingIds) {
            result += buildJsonObject {
                put("id", "web")
                config.webSearchEngine?.engine?.let { put("engine", it) }
                val maxResults = webSearch.maxUses ?: config.webSearchEngine?.maxResults
                maxResults?.let { put("max_results", it) }
                if (webSearch.allowedDomains.isNotEmpty()) {
                    putJsonArray("include_domains") { webSearch.allowedDomains.forEach { add(JsonPrimitive(it)) } }
                }
                if (webSearch.blockedDomains.isNotEmpty()) {
                    putJsonArray("exclude_domains") { webSearch.blockedDomains.forEach { add(JsonPrimitive(it)) } }
                }
                config.webSearchEngine?.searchPrompt?.let { put("search_prompt", it) }
            }
            existingIds += "web"
        }

        return result
    }

    private class ReasoningDetailsStreamState : StreamHookState {
        private val entries = mutableListOf<MutableMap<String, JsonElement>>()
        private val indexByKey = mutableMapOf<String, Int>()

        override fun onEvent(event: JsonObject, choice: JsonObject?, delta: JsonObject?) {
            val details = delta?.get("reasoning_details")?.takeUnless { it is JsonNull } as? JsonArray ?: return
            for (item in details) {
                val obj = item as? JsonObject ?: continue
                val type = obj["type"]?.jsonPrimitive?.contentOrNull
                val index = obj["index"]?.jsonPrimitive?.intOrNull
                val id = obj["id"]?.jsonPrimitive?.contentOrNull
                val key = when {
                    index != null -> "idx:$index:${type.orEmpty()}"
                    id != null -> "id:$id:${type.orEmpty()}"
                    else -> null
                }
                val existingIdx = key?.let(indexByKey::get)
                if (existingIdx == null) {
                    val copy = obj.toMutableMap()
                    val pos = entries.size
                    entries += copy
                    if (key != null) indexByKey[key] = pos
                } else {
                    val target = entries[existingIdx]
                    for ((field, value) in obj) {
                        if (value is JsonNull) continue
                        val existing = target[field]
                        if (field in APPENDABLE_FIELDS && existing is JsonPrimitive && existing.isString &&
                            value is JsonPrimitive && value.isString
                        ) {
                            target[field] = JsonPrimitive(existing.content + value.content)
                        } else {
                            target[field] = value
                        }
                    }
                }
            }
        }

        override fun additionalContentParts(): List<ContentPart> {
            if (entries.isEmpty()) return emptyList()
            val array = JsonArray(entries.map { JsonObject(it) })
            return listOf(ContentPart.ProviderData(OpenRouterProvider.ID, OpenRouterProvider.REASONING_DETAILS_TYPE, array))
        }

        companion object {
            private val APPENDABLE_FIELDS = setOf("text", "summary")
        }
    }
}

private fun ContentPart.isOpenRouterReasoningDetails(): Boolean =
    this is ContentPart.ProviderData &&
        provider == OpenRouterProvider.ID &&
        type == OpenRouterProvider.REASONING_DETAILS_TYPE

private fun OpenRouterRouting.toJsonMap(): Map<String, JsonElement> = buildMap {
    dataCollection?.let { put("data_collection", JsonPrimitive(it.wireValue)) }
    zdr?.let { put("zdr", JsonPrimitive(it)) }
    if (only.isNotEmpty()) put("only", JsonArray(only.map(::JsonPrimitive)))
    if (ignore.isNotEmpty()) put("ignore", JsonArray(ignore.map(::JsonPrimitive)))
    if (order.isNotEmpty()) put("order", JsonArray(order.map(::JsonPrimitive)))
    allowFallbacks?.let { put("allow_fallbacks", JsonPrimitive(it)) }
    requireParameters?.let { put("require_parameters", JsonPrimitive(it)) }
    sort?.let { put("sort", JsonPrimitive(it.wireValue)) }
    if (quantizations.isNotEmpty()) put("quantizations", JsonArray(quantizations.map(::JsonPrimitive)))
    maxPrice?.takeUnless { it.isEmpty() }?.let { price ->
        put("max_price", buildJsonObject {
            price.prompt?.let { put("prompt", it) }
            price.completion?.let { put("completion", it) }
            price.image?.let { put("image", it) }
            price.request?.let { put("request", it) }
        })
    }
    enforceDistillableText?.let { put("enforce_distillable_text", JsonPrimitive(it)) }
}

private fun documentFileData(source: ContentSource): String = when (source) {
    is ContentSource.Url -> source.url
    is ContentSource.Base64 -> "data:${source.mediaType};base64,${source.data}"
}

private fun documentFilename(source: ContentSource): String {
    if (source is ContentSource.Url) {
        val lastSegment = source.url.substringBefore('?').substringBefore('#').substringAfterLast('/')
        if (lastSegment.isNotBlank() && '.' in lastSegment) return lastSegment
    }
    val extension = when (source.mediaType.lowercase()) {
        "application/pdf" -> "pdf"
        "text/plain" -> "txt"
        "text/markdown" -> "md"
        "text/csv" -> "csv"
        "application/json" -> "json"
        else -> source.mediaType.substringAfter('/', "bin").substringBefore(';').ifBlank { "bin" }
    }
    return "document.$extension"
}

internal fun parseOpenRouterModel(obj: JsonObject): ProviderModelInfo? {
    val modelId = obj.nonBlankString("id") ?: return null

    val archObj = obj["architecture"]?.takeUnless { it is JsonNull } as? JsonObject
    val inputModalities = archObj?.stringSet("input_modalities").orEmpty()
    val outputModalities = archObj?.stringSet("output_modalities").orEmpty()
    val architecture = archObj?.let {
        ModelArchitecture(
            modality = it.nonBlankString("modality"),
            inputModalities = inputModalities,
            outputModalities = outputModalities,
            tokenizer = it.nonBlankString("tokenizer"),
            instructType = it.nonBlankString("instruct_type"),
        )
    }

    val pricingObj = obj["pricing"]?.takeUnless { it is JsonNull } as? JsonObject
    val pricing = pricingObj?.let {
        ModelPricing(
            prompt = it.bigDecimalOrNull("prompt"),
            completion = it.bigDecimalOrNull("completion"),
            image = it.bigDecimalOrNull("image"),
            request = it.bigDecimalOrNull("request"),
            webSearch = it.bigDecimalOrNull("web_search"),
            internalReasoning = it.bigDecimalOrNull("internal_reasoning"),
            inputCacheRead = it.bigDecimalOrNull("input_cache_read"),
            inputCacheWrite = it.bigDecimalOrNull("input_cache_write"),
        )
    }

    val topProviderObj = obj["top_provider"]?.takeUnless { it is JsonNull } as? JsonObject
    val topProvider = topProviderObj?.let {
        ModelTopProvider(
            contextLength = it["context_length"]?.takeUnless { v -> v is JsonNull }?.jsonPrimitive?.intOrNull,
            maxCompletionTokens = it["max_completion_tokens"]?.takeUnless { v -> v is JsonNull }?.jsonPrimitive?.intOrNull,
            isModerated = it["is_moderated"]?.takeUnless { v -> v is JsonNull }?.jsonPrimitive?.booleanOrNull,
        )
    }

    val supportedParameters = obj.stringSet("supported_parameters")
    val defaultParameters = (obj["default_parameters"]?.takeUnless { it is JsonNull } as? JsonObject)
        ?.toMap().orEmpty()
    val perRequestLimits = (obj["per_request_limits"]?.takeUnless { it is JsonNull } as? JsonObject)
        ?.toMap().orEmpty()

    val contextLength = obj["context_length"]?.takeUnless { it is JsonNull }?.jsonPrimitive?.intOrNull
        ?: topProvider?.contextLength
    val maxOutputTokens = topProvider?.maxCompletionTokens

    return ProviderModelInfo(
        id = modelId,
        canonicalSlug = obj.nonBlankString("canonical_slug"),
        name = obj.nonBlankString("name"),
        description = obj.nonBlankString("description"),
        createdAt = obj["created"]?.takeUnless { it is JsonNull }?.jsonPrimitive?.longOrNull,
        expirationDate = obj.nonBlankString("expiration_date"),
        contextLength = contextLength,
        maxOutputTokens = maxOutputTokens,
        architecture = architecture,
        pricing = pricing,
        topProvider = topProvider,
        supportedParameters = supportedParameters,
        defaultParameters = defaultParameters,
        perRequestLimits = perRequestLimits,
        huggingFaceId = obj.nonBlankString("hugging_face_id"),
        supportsVision = inputModalities.takeIf { it.isNotEmpty() }?.let { "image" in it },
        supportsTools = supportedParameters.takeIf { it.isNotEmpty() }?.let { "tools" in it },
        supportsStructuredOutput = supportedParameters.takeIf { it.isNotEmpty() }?.let { "structured_outputs" in it },
        supportsReasoning = supportedParameters.takeIf { it.isNotEmpty() }?.let {
            "reasoning" in it || "include_reasoning" in it
        },
        supportsDocuments = inputModalities.takeIf { it.isNotEmpty() }?.let { "file" in it },
        supportsAudio = inputModalities.takeIf { it.isNotEmpty() }?.let { "audio" in it },
        rawMetadata = obj,
    )
}

private fun JsonObject.nonBlankString(key: String): String? =
    (get(key) as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }

private fun JsonObject.stringSet(key: String): Set<String> =
    (get(key) as? JsonArray)
        ?.mapNotNull { (it as? JsonPrimitive)?.contentOrNull?.takeIf { s -> s.isNotBlank() } }
        ?.toSet()
        .orEmpty()

private fun JsonObject.bigDecimalOrNull(key: String): BigDecimal? {
    val raw = (get(key) as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() } ?: return null
    return runCatching { BigDecimal(raw) }.getOrNull()
}
