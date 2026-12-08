package org.tekfive.polyglot.gemini

import com.google.genai.Client
import com.google.genai.errors.ApiException
import com.google.genai.types.AutomaticFunctionCallingConfig
import com.google.genai.types.Blob
import com.google.genai.types.Content
import com.google.genai.types.ClientOptions
import com.google.genai.types.HttpOptions
import com.google.genai.types.EmbedContentConfig
import com.google.genai.types.FunctionCall
import com.google.genai.types.FunctionCallingConfig
import com.google.genai.types.FunctionDeclaration
import com.google.genai.types.FunctionResponse
import com.google.genai.types.GenerateContentConfig
import com.google.genai.types.GoogleSearch
import com.google.genai.types.GenerateContentResponse
import com.google.genai.types.ListModelsConfig
import com.google.genai.types.Part
import com.google.genai.types.ThinkingConfig
import com.google.genai.types.Tool
import com.google.genai.types.ToolConfig
import com.google.genai.types.ToolType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.longOrNull
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchProvider
import org.tekfive.polyglot.BatchResult
import org.tekfive.polyglot.BatchStatus
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatProvider
import org.tekfive.polyglot.WebSourceCollector
import org.tekfive.polyglot.validateWebSearch
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ChatResponse
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.ContentSource
import org.tekfive.polyglot.EmbeddingProvider
import org.tekfive.polyglot.EmbeddingRequest
import org.tekfive.polyglot.EmbeddingResponse
import org.tekfive.polyglot.FinishReason
import org.tekfive.polyglot.MessageRole
import org.tekfive.polyglot.ModelCatalogProvider
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ProviderModelInfo
import org.tekfive.polyglot.ReasoningEffort
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.ToolChoice
import org.tekfive.polyglot.CachedContentProvider
import org.tekfive.polyglot.CachedContentHandle
import org.tekfive.polyglot.CreateCachedContentRequest
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.validateInferenceSpeed
import org.tekfive.polyglot.validateCaching
import com.google.genai.types.CreateCachedContentConfig
import com.google.genai.types.UpdateCachedContentConfig
import java.time.Duration
import org.tekfive.polyglot.Usage
import java.util.Base64
import okhttp3.OkHttpClient

class GeminiConfig(
    internal val apiKey: String? = null,
    internal val vertexAi: Boolean = false,
    internal val project: String? = null,
    internal val location: String? = null,
    internal val baseUrl: String? = null,
    internal val httpClient: OkHttpClient? = null,
) {
    init {
        require(vertexAi || !apiKey.isNullOrBlank()) { "apiKey is required unless Vertex AI is enabled" }
        if (vertexAi) require(!project.isNullOrBlank() && !location.isNullOrBlank()) {
            "project and location are required for Vertex AI"
        }
    }

    override fun toString() = "GeminiConfig(apiKey=${if (apiKey == null) null else "<redacted>"}, vertexAi=$vertexAi, project=$project, location=$location)"
}

class GeminiProvider internal constructor(
    internal val client: Client,
    internal val vertexAi: Boolean,
    internal val batchInlineMaxBytes: Int = DEFAULT_BATCH_INLINE_MAX_BYTES,
) : ChatProvider, EmbeddingProvider, CachedContentProvider, ModelCatalogProvider, BatchProvider, AutoCloseable {
    constructor(config: GeminiConfig) : this(
        Client.builder()
            .vertexAI(config.vertexAi)
            .apply {
                config.apiKey?.let(::apiKey)
                config.project?.let(::project)
                config.location?.let(::location)
                config.baseUrl?.let { httpOptions(HttpOptions.builder().baseUrl(it).build()) }
                config.httpClient?.let { clientOptions(ClientOptions.builder().customHttpClient(it).build()) }
            }
            .build(),
        config.vertexAi,
    )

    override val id = ID
    override val capabilities = CAPABILITIES

    override suspend fun complete(request: ChatRequest): ChatResponse = withContext(Dispatchers.IO) {
        val config = request.toConfig()
        sdkCall { client.models.generateContent(request.target.model, request.toContents(), config) }
            .toPolyglot(request)
    }

    override fun stream(request: ChatRequest): Flow<StreamEvent> = flow {
        val sources = WebSourceCollector()
        val content = mutableListOf<ContentPart>()
        val pendingText = StringBuilder()
        var toolCallIndex = 0
        var usage = Usage()
        val metadata = mutableMapOf<String, String>()
        var finishReason = FinishReason.UNKNOWN
        val config = request.toConfig()

        fun flushPendingText() {
            if (pendingText.isNotEmpty()) {
                content += ContentPart.Text(pendingText.toString())
                pendingText.clear()
            }
        }

        sdkCall { client.models.generateContentStream(request.target.model, request.toContents(), config) }
            .use { stream ->
                for (chunk in stream) {
                    chunk.collectWebSources(sources)
                    metadata.putAll(chunk.servingMetadata())
                    chunk.usageMetadata().orElse(null)?.let {
                        usage = Usage(
                            it.promptTokenCount().orElse(null)?.toLong(),
                            it.candidatesTokenCount().orElse(null)?.toLong(),
                            it.thoughtsTokenCount().orElse(null)?.toLong(),
                            cacheReadInputTokens = it.cachedContentTokenCount().orElse(null)?.toLong(),
                        )
                    }
                    chunk.candidates().orElse(emptyList()).firstOrNull()?.finishReason()?.ifPresent {
                        finishReason = it.toString().toFinishReason()
                    }
                    for (part in chunk.parts().orEmpty()) {
                        val delta = part.text().orElse(null)
                        if (delta != null) {
                            if (part.thought().orElse(false)) {
                                emit(StreamEvent.ReasoningDelta(delta))
                            } else {
                                pendingText.append(delta)
                                emit(StreamEvent.TextDelta(delta))
                            }
                        }
                        val serverPart = part.toServerToolProviderData()
                        if (serverPart != null) {
                            flushPendingText()
                            content += serverPart
                        }
                        val call = part.functionCall().orElse(null)
                        if (call != null) {
                            flushPendingText()
                            val toolCall = call.toPolyglot(part.thoughtSignatureBase64())
                            content += toolCall
                            emit(
                                StreamEvent.ToolCallDelta(
                                    toolCallIndex++,
                                    toolCall.id,
                                    toolCall.name,
                                    toolCall.arguments.toString(),
                                ),
                            )
                        }
                    }
                }
            }
        flushPendingText()
        emit(StreamEvent.Completed(ChatResponse(
            request.target, content, usage, finishReason, providerMetadata = metadata.toMap(), webSources = sources.toList(),
        )))
    }.flowOn(Dispatchers.IO)

    override suspend fun embed(request: EmbeddingRequest): EmbeddingResponse = withContext(Dispatchers.IO) {
        val config = EmbedContentConfig.builder()
            .apply { request.dimensions?.let(::outputDimensionality) }
            .build()
        val response = sdkCall { client.models.embedContent(request.target.model, request.input, config) }
        EmbeddingResponse(
            request.target,
            response.embeddings().orElse(emptyList()).map { embedding ->
                embedding.values().orElse(emptyList()).toFloatArray()
            },
        )
    }

    override suspend fun listModels(): List<ProviderModelInfo> = withContext(Dispatchers.IO) {
        sdkCall {
            client.models.list(ListModelsConfig.builder().build()).mapNotNull { model ->
                val rawName = model.name().orElse(null)?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                val modelId = rawName.removePrefix("models/")
                val defaultParams = buildMap<String, JsonElement> {
                    model.temperature().orElse(null)?.let { put("temperature", JsonPrimitive(it)) }
                    model.topP().orElse(null)?.let { put("top_p", JsonPrimitive(it)) }
                    model.topK().orElse(null)?.let { put("top_k", JsonPrimitive(it)) }
                }
                ProviderModelInfo(
                    id = modelId,
                    canonicalSlug = rawName,
                    name = model.displayName().orElse(null)?.takeIf { it.isNotBlank() },
                    description = model.description().orElse(null)?.takeIf { it.isNotBlank() },
                    contextLength = model.inputTokenLimit().orElse(null),
                    maxOutputTokens = model.outputTokenLimit().orElse(null),
                    defaultParameters = defaultParams,
                    supportsReasoning = model.thinking().orElse(null),
                )
            }
        }
    }

    override suspend fun createCachedContent(request: CreateCachedContentRequest): CachedContentHandle = withContext(Dispatchers.IO) {
        require(request.target.provider == id) { "Cache target belongs to a different provider" }
        val chat = ChatRequest(request.target, request.messages, tools = request.tools, toolChoice = request.toolChoice)
        val generation = chat.toConfig()
        val config = CreateCachedContentConfig.builder()
            .contents(chat.toContents())
            .apply {
                generation.systemInstruction().ifPresent { systemInstruction(it) }
                generation.tools().ifPresent { tools(it) }
                generation.toolConfig().ifPresent { toolConfig(it) }
                request.ttl?.let { ttl(it) }
                request.displayName?.let { displayName(it) }
            }.build()
        sdkCall { client.caches.create(request.target.model, config) }.toHandle(request.target, request.tools.map { it.name }.toSet())
    }

    override suspend fun getCachedContent(handle: CachedContentHandle): CachedContentHandle = withContext(Dispatchers.IO) {
        require(handle.target.provider == id) { "Cache belongs to a different provider" }
        sdkCall { client.caches.get(handle.id, null) }.toHandle(handle.target, handle.toolNames)
    }

    override suspend fun updateCachedContent(handle: CachedContentHandle, ttl: Duration): CachedContentHandle = withContext(Dispatchers.IO) {
        require(handle.target.provider == id) { "Cache belongs to a different provider" }
        require(!ttl.isNegative && !ttl.isZero) { "Cache TTL must be positive" }
        sdkCall { client.caches.update(handle.id, UpdateCachedContentConfig.builder().ttl(ttl).build()) }.toHandle(handle.target, handle.toolNames)
    }

    override suspend fun deleteCachedContent(handle: CachedContentHandle): Unit = withContext(Dispatchers.IO) {
        require(handle.target.provider == id) { "Cache belongs to a different provider" }
        sdkCall { client.caches.delete(handle.id, null) }
        Unit
    }

    override suspend fun submit(items: List<BatchItem>): BatchHandle {
        return submitGeminiBatch(items)
    }

    override suspend fun status(handle: BatchHandle): BatchStatus {
        return getGeminiBatchStatus(handle)
    }

    override suspend fun results(handle: BatchHandle): List<BatchResult> {
        return getGeminiBatchResults(handle)
    }

    override suspend fun cancel(handle: BatchHandle): BatchStatus {
        return cancelGeminiBatch(handle)
    }

    override suspend fun delete(handle: BatchHandle) {
        deleteGeminiBatch(handle)
    }

    private fun com.google.genai.types.CachedContent.toHandle(target: org.tekfive.polyglot.ModelTarget, toolNames: Set<String>) = CachedContentHandle(
        target = target,
        id = name().orElseThrow { ProviderException(ID, ProviderErrorKind.INVALID_RESPONSE, "Gemini returned no cache ID") },
        expiresAt = expireTime().orElse(null),
        inputTokens = usageMetadata().orElse(null)?.totalTokenCount()?.orElse(null)?.toLong(),
        toolNames = toolNames,
    )

    override fun close() = client.close()

    internal fun ChatRequest.toContents(): List<Content> {
        val contents = mutableListOf<Content>()
        var pendingToolParts: MutableList<Part>? = null

        fun flushToolParts() {
            val parts = pendingToolParts
            if (parts != null) {
                if (parts.isNotEmpty()) {
                    contents += Content.builder().role("user").parts(parts).build()
                }
                pendingToolParts = null
            }
        }

        for (message in messages) {
            if (message.role == MessageRole.SYSTEM) {
                continue
            }
            if (message.role == MessageRole.TOOL) {
                var parts = pendingToolParts
                if (parts == null) {
                    parts = mutableListOf()
                    pendingToolParts = parts
                }
                for (part in message.content) {
                    val sdkPart = part.toPart()
                    if (sdkPart != null) {
                        parts += sdkPart
                    }
                }
                continue
            }
            flushToolParts()
            val role = if (message.role == MessageRole.ASSISTANT) "model" else "user"
            val parts = message.content.mapNotNull { it.toPart() }
            if (parts.isNotEmpty()) {
                contents += Content.builder()
                    .role(role)
                    .parts(parts)
                    .build()
            }
        }
        flushToolParts()
        return contents
    }

    private fun ContentPart.toPart(): Part? = when (this) {
        is ContentPart.Text -> Part.fromText(text)
        is ContentPart.Image -> source.toPart()
        is ContentPart.Document -> source.toPart()
        is ContentPart.Audio -> source.toPart()
        is ContentPart.ToolCall -> {
            val callBuilder = FunctionCall.builder()
                .name(name)
                .args(arguments.toAnyMap())
            if (id.isNotBlank()) {
                callBuilder.id(id)
            }
            val partBuilder = Part.builder().functionCall(callBuilder.build())
            if (!thoughtSignature.isNullOrBlank()) {
                partBuilder.thoughtSignature(Base64.getDecoder().decode(thoughtSignature))
            }
            partBuilder.build()
        }
        is ContentPart.ToolResult -> {
            val responseBuilder = FunctionResponse.builder()
                .name(name)
                .response(result.toAnyMap())
            if (callId.isNotBlank()) {
                responseBuilder.id(callId)
            }
            Part.builder().functionResponse(responseBuilder.build()).build()
        }
        is ContentPart.ProviderData -> {
            if (provider != ID || vertexAi) {
                null
            } else {
                Part.fromJson(data.toString())
            }
        }
    }

    private fun ContentSource.toPart(): Part = when (this) {
        is ContentSource.Url -> Part.fromUri(url, mediaType)
        is ContentSource.Base64 -> Part.builder()
            .inlineData(Blob.builder().mimeType(mediaType).data(Base64.getDecoder().decode(data)).build())
            .build()
    }

    internal fun ChatRequest.toConfig(forBatch: Boolean = false): GenerateContentConfig {
        validateCaching(this@GeminiProvider)
        validateInferenceSpeed(this@GeminiProvider)
        validateWebSearch(this@GeminiProvider)
        require(providerOptions.isEmpty()) { "Gemini providerOptions are not yet supported; use the typed request options" }
        val builder = GenerateContentConfig.builder()
        if (!forBatch) {
            options.inferenceSpeed?.let { speed ->
                if (vertexAi) {
                    // Force shared serving so a provisioned reservation cannot mask the selected tier.
                    builder.httpOptions(HttpOptions.builder().headers(buildMap {
                        put("X-Vertex-AI-LLM-Request-Type", "shared")
                        if (speed == InferenceSpeed.FAST) put("X-Vertex-AI-LLM-Shared-Request-Type", "priority")
                    }).build())
                } else {
                    builder.serviceTier(if (speed == InferenceSpeed.STANDARD) "standard" else "priority")
                }
            }
        }
        caching?.cachedContent?.let { builder.cachedContent(it.id) }
        messages.filter { it.role == MessageRole.SYSTEM }
            .joinToString("\n\n") { it.text }
            .takeIf { it.isNotBlank() }
            ?.let { builder.systemInstruction(Content.fromParts(Part.fromText(it))) }
        options.temperature?.let { builder.temperature(it.toFloat()) }
        options.maxOutputTokens?.let(builder::maxOutputTokens)
        options.topP?.let { builder.topP(it.toFloat()) }
        options.topK?.let { builder.topK(it.toFloat()) }
        if (options.stopSequences.isNotEmpty()) builder.stopSequences(options.stopSequences)
        options.presencePenalty?.let { builder.presencePenalty(it.toFloat()) }
        options.frequencyPenalty?.let { builder.frequencyPenalty(it.toFloat()) }
        options.reasoningEffort?.takeUnless { it == ReasoningEffort.NONE }?.let {
            builder.thinkingConfig(
                ThinkingConfig.builder().includeThoughts(true).thinkingLevel(it.name).build(),
            )
        }
        when (val format = responseFormat) {
            ResponseFormat.Text -> Unit
            ResponseFormat.Json -> builder.responseMimeType("application/json")
            is ResponseFormat.JsonSchema -> {
                builder.responseMimeType("application/json")
                builder.responseJsonSchema(format.schema.toAnyMap())
            }
        }
        val sdkTools = mutableListOf<Tool>()
        if (tools.isNotEmpty()) {
            val declarations = tools.map {
                FunctionDeclaration.builder()
                    .name(it.name)
                    .description(it.description)
                    .parametersJsonSchema(it.inputSchema.toAnyMap())
                    .build()
            }
            sdkTools += Tool.builder().functionDeclarations(declarations).build()
        }
        webSearch?.let { search ->
            require(search.allowedDomains.isEmpty() && search.maxUses == null) {
                "Gemini Google Search does not support allowedDomains or maxUses"
            }
            require(vertexAi || search.blockedDomains.isEmpty()) { "Gemini blockedDomains requires Vertex AI" }
            // Function declarations are executed by the caller, while Google Search runs on the server.
            builder.automaticFunctionCalling(AutomaticFunctionCallingConfig.builder().disable(true))
            val googleSearch = GoogleSearch.builder().apply {
                if (search.blockedDomains.isNotEmpty()) excludeDomains(search.blockedDomains)
            }.build()
            sdkTools += Tool.builder().googleSearch(googleSearch).build()
        }
        if (sdkTools.isNotEmpty()) builder.tools(sdkTools)
        // Gemini Developer API requires includeServerSideToolInvocations when mixing built-in search and functions.
        val includeServerSideToolInvocations = !vertexAi && webSearch != null && tools.isNotEmpty()
        val choice = toolChoice
        if (choice != null || includeServerSideToolInvocations) {
            val toolConfig = ToolConfig.builder()
            if (includeServerSideToolInvocations) {
                toolConfig.includeServerSideToolInvocations(true)
            }
            if (choice != null) {
                val functionConfig = FunctionCallingConfig.builder()
                when (choice) {
                    ToolChoice.Auto -> functionConfig.mode("AUTO")
                    ToolChoice.None -> functionConfig.mode("NONE")
                    ToolChoice.Required -> functionConfig.mode("ANY")
                    is ToolChoice.Named -> functionConfig.mode("ANY").allowedFunctionNames(choice.name)
                }
                toolConfig.functionCallingConfig(functionConfig.build())
            }
            builder.toolConfig(toolConfig.build())
        }
        return builder.build()
    }

    private fun GenerateContentResponse.toPolyglot(request: ChatRequest): ChatResponse {
        return toPolyglot(request.target, parseStructuredOutput = request.responseFormat != ResponseFormat.Text)
    }

    internal fun GenerateContentResponse.toPolyglot(
        target: ModelTarget,
        parseStructuredOutput: Boolean,
        autoDetectJsonOutput: Boolean = false,
    ): ChatResponse {
        val content = buildList {
            for (part in parts().orEmpty()) {
                val partText = part.text().orElse(null)
                if (partText != null && partText.isNotEmpty() && !part.thought().orElse(false)) {
                    add(ContentPart.Text(partText))
                }
                val serverPart = part.toServerToolProviderData()
                if (serverPart != null) {
                    add(serverPart)
                }
                val call = part.functionCall().orElse(null)
                if (call != null) {
                    add(call.toPolyglot(part.thoughtSignatureBase64()))
                }
            }
        }
        val reasoning = parts().orEmpty()
            .filter { it.thought().orElse(false) }
            .joinToString("") { it.text().orElse("") }
        val usage = usageMetadata().orElse(null)
        val text = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }
        val shouldParseStructured = if (parseStructuredOutput) {
            text.isNotBlank()
        } else if (autoDetectJsonOutput) {
            val trimmed = text.trim()
            (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
                (trimmed.startsWith("[") && trimmed.endsWith("]"))
        } else {
            false
        }
        val structuredOutput = if (shouldParseStructured) {
            runCatching { JSON.parseToJsonElement(text) }.getOrNull()
        } else {
            null
        }
        val finishReason = candidates().orElse(emptyList())
            .firstOrNull()
            ?.finishReason()
            ?.orElse(null)
            ?.toString()
            ?.toFinishReason()
            ?: FinishReason.UNKNOWN
        return ChatResponse(
            target,
            content,
            Usage(
                usage?.promptTokenCount()?.orElse(null)?.toLong(),
                usage?.candidatesTokenCount()?.orElse(null)?.toLong(),
                usage?.thoughtsTokenCount()?.orElse(null)?.toLong(),
                cacheReadInputTokens = usage?.cachedContentTokenCount()?.orElse(null)?.toLong(),
            ),
            finishReason,
            structuredOutput,
            responseId().orElse(null)?.let { mapOf("requestId" to it) }.orEmpty() + servingMetadata(),
            reasoning.takeIf { it.isNotEmpty() },
            webSources = WebSourceCollector().also { collectWebSources(it) }.toList(),
        )
    }

    private fun GenerateContentResponse.collectWebSources(sources: WebSourceCollector) {
        for (candidate in candidates().orElse(emptyList())) {
            for (chunk in candidate.groundingMetadata().flatMap { it.groundingChunks() }.orElse(emptyList())) {
                chunk.web().ifPresent { sources.add(it.uri().orElse(null), it.title().orElse(null)) }
            }
            val parts = candidate.content().flatMap { it.parts() }.orElse(emptyList())
            for (part in parts) {
                val toolResponse = part.toolResponse().orElse(null) ?: continue
                val toolType = toolResponse.toolType().orElse(null)?.knownEnum()
                if (toolType in WEB_SOURCE_TOOL_TYPES) {
                    collectWebSourcesFromValue(toolResponse.response().orElse(null), sources)
                }
            }
        }
    }

    private fun collectWebSourcesFromValue(value: Any?, sources: WebSourceCollector) {
        when (value) {
            is Map<*, *> -> {
                val url = (value["url"] as? String) ?: (value["uri"] as? String)
                if (url != null && (url.startsWith("https://") || url.startsWith("http://"))) {
                    sources.add(url, value["title"] as? String)
                }
                for (entryValue in value.values) {
                    collectWebSourcesFromValue(entryValue, sources)
                }
            }
            is Iterable<*> -> {
                for (item in value) {
                    collectWebSourcesFromValue(item, sources)
                }
            }
        }
    }

    private fun Part.toServerToolProviderData(): ContentPart.ProviderData? {
        val type = when {
            toolCall().isPresent -> SERVER_TOOL_CALL_TYPE
            toolResponse().isPresent -> SERVER_TOOL_RESPONSE_TYPE
            else -> return null
        }
        return ContentPart.ProviderData(ID, type, JSON.parseToJsonElement(toJson()))
    }

    private fun GenerateContentResponse.servingMetadata(): Map<String, String> = buildMap {
        sdkHttpResponse().orElse(null)?.headers()?.orElse(null)
            ?.entries?.firstOrNull { it.key.equals("x-gemini-service-tier", ignoreCase = true) }
            ?.value?.let { put("serviceTier", it) }
        usageMetadata().orElse(null)?.trafficType()?.orElse(null)?.let { put("trafficType", it.toString()) }
    }

    private fun Part.thoughtSignatureBase64(): String? {
        val bytes = thoughtSignature().orElse(null)
        if (bytes == null || bytes.isEmpty()) {
            return null
        }
        return Base64.getEncoder().encodeToString(bytes)
    }

    private fun FunctionCall.toPolyglot(thoughtSignature: String? = null): ContentPart.ToolCall {
        val arguments = JsonObject(args().orElse(emptyMap()).mapValues { (_, value) -> value.toJsonElement() })
        val callName = name().orElse("tool")
        return ContentPart.ToolCall(id().orElse(callName), callName, arguments, thoughtSignature)
    }

    internal inline fun <T> sdkCall(block: () -> T): T = try {
        block()
    } catch (error: ApiException) {
        val status = error.code()
        val kind = when (status) {
            400, 422 -> ProviderErrorKind.INVALID_REQUEST
            401 -> ProviderErrorKind.AUTHENTICATION
            403 -> ProviderErrorKind.PERMISSION
            404 -> ProviderErrorKind.NOT_FOUND
            408 -> ProviderErrorKind.TIMEOUT
            429 -> ProviderErrorKind.RATE_LIMIT
            in 500..599 -> ProviderErrorKind.PROVIDER_UNAVAILABLE
            else -> ProviderErrorKind.UNKNOWN
        }
        throw ProviderException(ID, kind, error.message ?: "Gemini request failed", status, cause = error)
    } catch (error: RuntimeException) {
        throw ProviderException(ID, ProviderErrorKind.NETWORK, error.message ?: "Gemini request failed", cause = error)
    }

    companion object {
        val ID = ProviderId("gemini")
        val CAPABILITIES = setOf(
            Capability.INFERENCE_SPEED_STANDARD,
            Capability.INFERENCE_SPEED_FAST,
            Capability.PROMPT_CACHING,
            Capability.CACHED_CONTENT,
            Capability.CHAT,
            Capability.WEB_SEARCH,
            Capability.STREAMING,
            Capability.STREAMING_TOOL_CALLS,
            Capability.STRUCTURED_OUTPUT,
            Capability.JSON_OUTPUT,
            Capability.TOOLS,
            Capability.REASONING,
            Capability.IMAGE_INPUT,
            Capability.DOCUMENT_INPUT,
            Capability.AUDIO_INPUT,
            Capability.EMBEDDINGS,
            Capability.BATCH,
            Capability.MODEL_CATALOG,
        )
        internal val JSON = Json { ignoreUnknownKeys = true }
        internal const val DEFAULT_BATCH_INLINE_MAX_BYTES = 15 * 1024 * 1024
        private const val SERVER_TOOL_CALL_TYPE = "toolCall"
        private const val SERVER_TOOL_RESPONSE_TYPE = "toolResponse"
        private val WEB_SOURCE_TOOL_TYPES = setOf(
            ToolType.Known.GOOGLE_SEARCH_WEB,
            ToolType.Known.GOOGLE_SEARCH_IMAGE,
            ToolType.Known.URL_CONTEXT,
        )
    }
}

private fun String.toFinishReason() = when (uppercase()) {
    "STOP" -> FinishReason.STOP
    "MAX_TOKENS" -> FinishReason.MAX_TOKENS
    "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII" -> FinishReason.CONTENT_FILTER
    else -> FinishReason.UNKNOWN
}

private fun JsonObject.toAnyMap(): Map<String, Any> = mapValues { (_, value) -> value.toAny() ?: "null" }

private fun JsonElement.toAnyMap(): Map<String, Any> = (this as? JsonObject)?.toAnyMap() ?: mapOf("result" to (toAny() ?: "null"))

private fun JsonElement.toAny(): Any? = when (this) {
    JsonNull -> null
    is JsonObject -> toAnyMap()
    is JsonArray -> map { it.toAny() }
    is JsonPrimitive -> booleanOrNull ?: longOrNull ?: doubleOrNull ?: contentOrNull
}

internal fun Any?.toJsonElement(): JsonElement = when (this) {
    null -> JsonNull
    is JsonElement -> this
    is Map<*, *> -> JsonObject(entries.associate { (key, value) -> key.toString() to value.toJsonElement() })
    is Iterable<*> -> JsonArray(map { it.toJsonElement() })
    is Array<*> -> JsonArray(map { it.toJsonElement() })
    is Boolean -> JsonPrimitive(this)
    is Number -> JsonPrimitive(this)
    else -> JsonPrimitive(toString())
}
