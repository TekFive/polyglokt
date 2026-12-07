package org.tekfive.polyglot.openaicompatible

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import okhttp3.Call
import okhttp3.Callback
import okhttp3.Headers
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.tekfive.polyglot.AccessTokenProvider
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatProvider
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ChatResponse
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.ContentSource
import org.tekfive.polyglot.EmbeddingProvider
import org.tekfive.polyglot.EmbeddingRequest
import org.tekfive.polyglot.EmbeddingResponse
import org.tekfive.polyglot.FinishReason
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.ModelCatalogProvider
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ProviderModelInfo
import org.tekfive.polyglot.RateLimits
import org.tekfive.polyglot.ReasoningEffort
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.ToolChoice
import org.tekfive.polyglot.Usage
import org.tekfive.polyglot.WebSourceCollector
import org.tekfive.polyglot.validateCaching
import org.tekfive.polyglot.validateInferenceSpeed
import org.tekfive.polyglot.validateWebSearch
import java.io.IOException
import java.time.Duration
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Adapter for services that implement the OpenAI Chat Completions, Embeddings, and Models HTTP APIs.
 * Use the dedicated provider modules for OpenAI itself and other vendors with official SDKs.
 *
 * [tokenProvider] supplies credentials before each operation. Authorization in [extraHeaders]
 * is rejected, and redirects are disabled on the supplied [client] to keep credentials at the
 * configured endpoint. Other client settings and shared connection resources are preserved.
 *
 * Implements [AutoCloseable]; calling [close] releases the internal [OkHttpClient] when one was
 * created by this adapter, and leaves a caller-supplied [client] open.
 */
open class OpenAiCompatibleProvider(
    override val id: ProviderId,
    private val tokenProvider: AccessTokenProvider,
    baseUrl: String,
    client: OkHttpClient? = null,
    extraHeaders: Map<String, String> = emptyMap(),
    override val capabilities: Set<Capability> = DEFAULT_CAPABILITIES,
    protected val json: Json = DEFAULT_JSON,
    private val cacheKeyHeader: String? = null,
) : ChatProvider, EmbeddingProvider, ModelCatalogProvider, AutoCloseable {
    constructor(
        id: ProviderId,
        apiKey: String,
        baseUrl: String,
        client: OkHttpClient? = null,
        extraHeaders: Map<String, String> = emptyMap(),
        capabilities: Set<Capability> = DEFAULT_CAPABILITIES,
        json: Json = DEFAULT_JSON,
    ) : this(id, AccessTokenProvider { apiKey }, baseUrl, client, extraHeaders, capabilities, json)

    init {
        require(extraHeaders.keys.none { it.equals("Authorization", ignoreCase = true) }) {
            "Use apiKey or tokenProvider to configure Authorization"
        }
    }

    private val ownsClient: Boolean = client == null

    // Credentials and request bodies must stay at the configured endpoint, including same-host redirects.
    private val httpClient: OkHttpClient = (client ?: OkHttpClient())
        .newBuilder()
        .followRedirects(false)
        .followSslRedirects(false)
        .build()
    private val endpoint = baseUrl.trimEnd('/').removeSuffix("/v1").toHttpUrl()
    private val headers = Headers.Builder()
        .apply { extraHeaders.forEach { (name, value) -> add(name, value) } }
        .build()

    override suspend fun complete(request: ChatRequest): ChatResponse {
        val response = executePost("v1/chat/completions", chatBody(request, stream = false), request.caching?.key)
        return response.use { httpResponse ->
            val body = responseBody(httpResponse)
            val root = runCatching { json.parseToJsonElement(body).jsonObject }
                .getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Response was not a JSON object", it) }
            parseChatResponse(request, root, httpResponse.header("x-request-id")).copy(
                rateLimits = httpResponse.toRateLimits(),
            )
        }
    }

    override fun stream(request: ChatRequest): Flow<StreamEvent> = flow {
        val response = executePost("v1/chat/completions", chatBody(request, stream = true), request.caching?.key)
        response.use { httpResponse ->
            if (!httpResponse.isSuccessful) throw httpError(httpResponse, httpResponse.body.string())
            val requestIdHeader = httpResponse.header("x-request-id")
            val source = httpResponse.body.source()
            val text = StringBuilder()
            val reasoning = StringBuilder()
            val sources = WebSourceCollector()
            var finishReason = FinishReason.UNKNOWN
            var usage = Usage()
            val metadata = mutableMapOf<String, String>()
            val toolCalls = linkedMapOf<Int, MutableToolCall>()
            val streamState = createStreamState()

            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.removePrefix("data:").trim()
                if (data == "[DONE]") break
                if (data.isEmpty()) continue

                val event = runCatching { json.parseToJsonElement(data).jsonObject }
                    .getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Invalid SSE event", it) }
                event["error"]?.takeUnless { it is JsonNull }?.let {
                    throw payloadError(it, requestId = requestIdHeader)
                }
                event["id"]?.jsonPrimitive?.contentOrNull?.let { metadata["requestId"] = it }
                event["model"]?.jsonPrimitive?.contentOrNull?.let { metadata["reportedModel"] = it }
                event["service_tier"]?.jsonPrimitive?.contentOrNull?.let { metadata["serviceTier"] = it }
                extractResponseMetadata(event, metadata)
                event["usage"]?.takeUnless { it is JsonNull }?.jsonObject?.let { usage = parseUsage(it) }
                event.collectWebSources(sources)
                val choice = event["choices"]?.takeUnless { it is JsonNull }?.jsonArray?.firstOrNull()?.jsonObject
                if (choice == null) {
                    streamState?.onEvent(event, null, null)
                    continue
                }
                finishReason = choice["finish_reason"]?.jsonPrimitive?.contentOrNull?.toFinishReason() ?: finishReason
                val delta = choice["delta"]?.takeUnless { it is JsonNull }?.jsonObject
                streamState?.onEvent(event, choice, delta)
                if (delta == null) continue
                delta["content"]?.jsonPrimitive?.contentOrNull?.let {
                    text.append(it)
                    emit(StreamEvent.TextDelta(it))
                }
                delta.reasoningText()?.let {
                    reasoning.append(it)
                    emit(StreamEvent.ReasoningDelta(it))
                }
                delta["tool_calls"]?.takeUnless { it is JsonNull }?.jsonArray?.forEach { part ->
                    val value = part.jsonObject
                    val index = value["index"]?.jsonPrimitive?.intOrNull ?: 0
                    val function = value["function"]?.takeUnless { it is JsonNull }?.jsonObject
                    val accumulator = toolCalls.getOrPut(index) { MutableToolCall() }
                    value["id"]?.jsonPrimitive?.contentOrNull?.let { accumulator.id = it }
                    function?.get("name")?.jsonPrimitive?.contentOrNull?.let { accumulator.name = it }
                    val arguments = function?.get("arguments")?.jsonPrimitive?.contentOrNull
                    arguments?.let { accumulator.arguments.append(it) }
                    emit(StreamEvent.ToolCallDelta(index, accumulator.id, accumulator.name, arguments))
                }
            }

            val content = buildList {
                if (text.isNotEmpty()) add(ContentPart.Text(text.toString()))
                toolCalls.values.forEach { add(it.toContentPart()) }
                streamState?.additionalContentParts()?.let(::addAll)
            }
            emit(
                StreamEvent.Completed(
                    ChatResponse(
                        request.target,
                        content,
                        usage,
                        finishReason,
                        reasoning = reasoning.toString().takeIf { it.isNotEmpty() },
                        rateLimits = httpResponse.toRateLimits(),
                        webSources = sources.toList(),
                        providerMetadata = metadata.toMap(),
                    ),
                ),
            )
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun embed(request: EmbeddingRequest): EmbeddingResponse {
        val payload = buildJsonObject {
            put("model", request.target.model)
            putJsonArray("input") { request.input.forEach { add(JsonPrimitive(it)) } }
            request.dimensions?.let { put("dimensions", it) }
        }
        val response = executePost("v1/embeddings", payload)
        return response.use { httpResponse ->
            val body = responseBody(httpResponse)
            val root = runCatching { json.parseToJsonElement(body).jsonObject }
                .getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Response was not a JSON object", it) }
            root["error"]?.takeUnless { it is JsonNull }?.let {
                throw payloadError(it, requestId = httpResponse.header("x-request-id"))
            }
            val embeddings = root["data"]?.jsonArray.orEmpty()
                .sortedBy { it.jsonObject["index"]?.jsonPrimitive?.intOrNull ?: 0 }
                .map { item ->
                    item.jsonObject["embedding"]!!.jsonArray
                        .map { it.jsonPrimitive.doubleOrNull?.toFloat() ?: 0f }
                        .toFloatArray()
                }
            EmbeddingResponse(request.target, embeddings, parseUsage(root["usage"]?.takeUnless { it is JsonNull }?.jsonObject))
        }
    }

    override suspend fun listModels(): List<ProviderModelInfo> {
        val response = executeGet("v1/models")
        return response.use { httpResponse ->
            val body = responseBody(httpResponse)
            val root = runCatching { json.parseToJsonElement(body).jsonObject }
                .getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Models response was not a JSON object", it) }
            root["error"]?.takeUnless { it is JsonNull }?.let {
                throw payloadError(it, requestId = httpResponse.header("x-request-id"))
            }
            parseModelsResponse(root)
        }
    }

    override fun close() {
        if (ownsClient) {
            httpClient.dispatcher.executorService.shutdown()
            httpClient.connectionPool.evictAll()
            httpClient.cache?.close()
        }
    }

    protected open fun chatBody(request: ChatRequest, stream: Boolean): JsonObject {
        request.validateCaching(this)
        request.validateInferenceSpeed(this)
        request.validateWebSearch(this)
        return buildJsonObject {
            request.options.inferenceSpeed?.let {
                put("service_tier", when (it) {
                    InferenceSpeed.STANDARD -> "default"
                    InferenceSpeed.FAST -> "priority"
                    InferenceSpeed.ULTRAFAST -> "ultrafast"
                })
            }
            writeWebSearch(this, request)
            put("model", request.target.model)
            put("stream", stream)
            if (stream) putJsonObject("stream_options") { put("include_usage", true) }
            putJsonArray("messages") {
                request.messages.forEachIndexed { index, value ->
                    val mapped = message(value) ?: return@forEachIndexed
                    add(if (index in request.caching?.messageBreakpoints.orEmpty()) withCacheBreakpoint(mapped) else mapped)
                }
            }
            request.caching?.let { cache ->
                if (cacheKeyHeader == null) cache.key?.let { put("prompt_cache_key", it) }
                require(cache.ttl == null || cache.ttl == Duration.ofMinutes(30)) { "OpenAI-format cache TTL must be 30 minutes" }
                if (cache.ttl != null || cache.messageBreakpoints.isNotEmpty()) putJsonObject("prompt_cache_options") {
                    put("mode", if (cache.messageBreakpoints.isEmpty()) "implicit" else "explicit")
                    cache.ttl?.let { put("ttl", "30m") }
                }
            }
            request.options.temperature?.let { put("temperature", it) }
            request.options.maxOutputTokens?.let { put("max_completion_tokens", it) }
            request.options.topP?.let { put("top_p", it) }
            request.options.presencePenalty?.let { put("presence_penalty", it) }
            request.options.frequencyPenalty?.let { put("frequency_penalty", it) }
            writeReasoning(this, request)
            if (request.options.stopSequences.isNotEmpty()) {
                putJsonArray("stop") { request.options.stopSequences.forEach { add(JsonPrimitive(it)) } }
            }
            if (request.tools.isNotEmpty()) {
                putJsonArray("tools") {
                    request.tools.forEach { tool ->
                        add(buildJsonObject {
                            put("type", "function")
                            putJsonObject("function") {
                                put("name", tool.name)
                                put("description", tool.description)
                                put("parameters", tool.inputSchema)
                            }
                        })
                    }
                }
            }
            request.toolChoice?.let { put("tool_choice", toolChoice(it)) }
            when (val format = request.responseFormat) {
                ResponseFormat.Text -> Unit
                ResponseFormat.Json -> putJsonObject("response_format") {
                    put("type", "json_object")
                }
                is ResponseFormat.JsonSchema -> putJsonObject("response_format") {
                    put("type", "json_schema")
                    putJsonObject("json_schema") {
                        put("name", format.name)
                        format.description?.let { put("description", it) }
                        put("strict", format.strict)
                        put("schema", format.schema)
                    }
                }
            }
            customizeChatBody(this, request, stream)
            applyProviderOptions(this, request)
        }
    }

    protected open fun writeWebSearch(builder: JsonObjectBuilder, request: ChatRequest) {
        request.webSearch?.let { search ->
            builder.putJsonObject("search_parameters") {
                put("mode", "auto")
                put("return_citations", true)
                search.maxUses?.let { put("max_search_results", it) }
                putJsonArray("sources") {
                    add(buildJsonObject {
                        put("type", "web")
                        if (search.allowedDomains.isNotEmpty()) putJsonArray("allowed_websites") {
                            search.allowedDomains.forEach { add(JsonPrimitive(it)) }
                        }
                        if (search.blockedDomains.isNotEmpty()) putJsonArray("excluded_websites") {
                            search.blockedDomains.forEach { add(JsonPrimitive(it)) }
                        }
                    })
                }
            }
        }
    }

    protected open fun writeReasoning(builder: JsonObjectBuilder, request: ChatRequest) {
        request.options.reasoningEffort
            ?.takeUnless { it == ReasoningEffort.NONE }
            ?.let { builder.put("reasoning_effort", it.name.lowercase()) }
    }

    protected open fun customizeChatBody(builder: JsonObjectBuilder, request: ChatRequest, stream: Boolean) = Unit

    protected open fun applyProviderOptions(builder: JsonObjectBuilder, request: ChatRequest) {
        request.providerOptions.forEach { (key, value) -> builder.put(key, value) }
    }

    protected open fun hasReplayableProviderData(message: Message): Boolean = false

    protected open fun customizeSerializedMessage(builder: JsonObjectBuilder, message: Message) = Unit

    protected open fun documentPart(source: ContentSource): JsonObject =
        error("The OpenAI-compatible format has no portable document part")

    protected open fun extractMessageContentParts(message: JsonObject): List<ContentPart> = emptyList()

    protected open fun extractResponseMetadata(root: JsonObject, target: MutableMap<String, String>) = Unit

    protected open fun createStreamState(): StreamHookState? = null

    protected interface StreamHookState {
        fun onEvent(event: JsonObject, choice: JsonObject?, delta: JsonObject?)
        fun additionalContentParts(): List<ContentPart> = emptyList()
    }

    protected open fun parseModelsResponse(root: JsonObject): List<ProviderModelInfo> {
        val data = root["data"]?.takeUnless { it is JsonNull }?.jsonArray.orEmpty()
        return data.mapNotNull { element ->
            val obj = element as? JsonObject ?: return@mapNotNull null
            val modelId = obj["id"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
            ProviderModelInfo(
                id = modelId,
                name = obj["name"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() },
                description = obj["description"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() },
                createdAt = obj["created"]?.jsonPrimitive?.longOrNull,
                contextLength = obj["context_length"]?.jsonPrimitive?.intOrNull
                    ?: obj["max_model_len"]?.jsonPrimitive?.intOrNull,
                maxOutputTokens = obj["max_output_tokens"]?.jsonPrimitive?.intOrNull,
                ownedBy = obj["owned_by"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() },
                rawMetadata = obj,
            )
        }
    }

    private fun message(message: Message): JsonObject? {
        val portableParts = message.content.filterNot { it is ContentPart.ProviderData }
        if (portableParts.isEmpty() && !hasReplayableProviderData(message)) {
            return null
        }
        return buildJsonObject {
            put("role", message.role.name.lowercase())
            val toolResult = portableParts.singleOrNull() as? ContentPart.ToolResult
            if (toolResult != null) {
                put("role", "tool")
                put("tool_call_id", toolResult.callId)
                put("content", toolResult.result.toString())
                customizeSerializedMessage(this, message)
                return@buildJsonObject
            }
            val toolCallParts = portableParts.filterIsInstance<ContentPart.ToolCall>()
            val nonToolParts = portableParts.filterNot { it is ContentPart.ToolCall || it is ContentPart.ToolResult }
            if (nonToolParts.isNotEmpty()) {
                if (nonToolParts.all { it is ContentPart.Text }) {
                    put("content", nonToolParts.filterIsInstance<ContentPart.Text>().joinToString("") { it.text })
                } else {
                    putJsonArray("content") {
                        nonToolParts.forEach { part ->
                            when (part) {
                                is ContentPart.Text -> add(buildJsonObject { put("type", "text"); put("text", part.text) })
                                is ContentPart.Image -> add(imagePart(part.source))
                                is ContentPart.Audio -> add(audioPart(part.source))
                                is ContentPart.Document -> add(documentPart(part.source))
                                is ContentPart.ToolCall, is ContentPart.ToolResult, is ContentPart.ProviderData -> Unit
                            }
                        }
                    }
                }
            }
            if (toolCallParts.isNotEmpty()) putJsonArray("tool_calls") {
                toolCallParts.forEach { call ->
                    add(buildJsonObject {
                        put("id", call.id)
                        put("type", "function")
                        putJsonObject("function") { put("name", call.name); put("arguments", call.arguments.toString()) }
                    })
                }
            }
            customizeSerializedMessage(this, message)
        }
    }

    private fun imagePart(source: ContentSource) = buildJsonObject {
        put("type", "image_url")
        putJsonObject("image_url") { put("url", source.asUrl()) }
    }

    private fun audioPart(source: ContentSource) = buildJsonObject {
        require(source is ContentSource.Base64) { "Audio input must be base64 encoded" }
        put("type", "input_audio")
        putJsonObject("input_audio") {
            put("data", source.data)
            put("format", source.mediaType.substringAfter('/'))
        }
    }

    private fun toolChoice(choice: ToolChoice): JsonElement = when (choice) {
        ToolChoice.Auto -> JsonPrimitive("auto")
        ToolChoice.None -> JsonPrimitive("none")
        ToolChoice.Required -> JsonPrimitive("required")
        is ToolChoice.Named -> buildJsonObject {
            put("type", "function")
            putJsonObject("function") { put("name", choice.name) }
        }
    }

    private fun parseChatResponse(request: ChatRequest, root: JsonObject, requestIdHeader: String?): ChatResponse {
        root["error"]?.takeUnless { it is JsonNull }?.let {
            throw payloadError(it, requestId = requestIdHeader)
        }
        val choice = root["choices"]?.takeUnless { it is JsonNull }?.jsonArray?.firstOrNull()?.jsonObject
            ?: throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Response contained no choices")
        val message = choice["message"]?.takeUnless { it is JsonNull }?.jsonObject
            ?: throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Choice contained no message")
        val content = buildList {
            message["content"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotEmpty() }?.let { add(ContentPart.Text(it)) }
            message["tool_calls"]?.takeUnless { it is JsonNull }?.jsonArray?.forEach { item ->
                val call = item.jsonObject
                val function = call["function"]!!.jsonObject
                val arguments = function["arguments"]?.jsonPrimitive?.contentOrNull.orEmpty()
                add(
                    ContentPart.ToolCall(
                        call["id"]?.jsonPrimitive?.contentOrNull.orEmpty(),
                        function["name"]?.jsonPrimitive?.contentOrNull.orEmpty(),
                        parseArguments(arguments),
                    ),
                )
            }
            addAll(extractMessageContentParts(message))
        }
        val text = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }
        val structured = if (request.responseFormat != ResponseFormat.Text && text.isNotBlank()) {
            runCatching { json.parseToJsonElement(text) }.getOrNull()
        } else null
        val metadata = buildMap {
            root["id"]?.jsonPrimitive?.contentOrNull?.let { put("requestId", it) }
            root["model"]?.jsonPrimitive?.contentOrNull?.let { put("reportedModel", it) }
            root["service_tier"]?.jsonPrimitive?.contentOrNull?.let { put("serviceTier", it) }
            extractResponseMetadata(root, this)
        }
        return ChatResponse(
            target = request.target,
            content = content,
            usage = parseUsage(root["usage"]?.takeUnless { it is JsonNull }?.jsonObject),
            finishReason = choice["finish_reason"]?.jsonPrimitive?.contentOrNull.toFinishReason(),
            structuredOutput = structured,
            providerMetadata = metadata,
            reasoning = message.reasoningText(),
            webSources = WebSourceCollector().also { root.collectWebSources(it) }.toList(),
        )
    }

    private fun JsonObject.collectWebSources(sources: WebSourceCollector) {
        (get("citations") as? JsonArray)?.forEach { citation ->
            when (citation) {
                is JsonPrimitive -> if (citation.isString) sources.add(citation.content)
                is JsonObject -> sources.add(citation.string("url"), citation.string("title"))
                else -> Unit
            }
        }
        (get("choices") as? JsonArray)?.forEach { choice ->
            for (field in listOf("message", "delta")) {
                val message = (choice as? JsonObject)?.get(field) as? JsonObject ?: continue
                (message["annotations"] as? JsonArray)?.forEach { item ->
                    val annotation = item as? JsonObject
                    if (annotation?.string("type") == "url_citation") {
                        val citation = annotation["url_citation"] as? JsonObject ?: annotation
                        sources.add(citation.string("url"), citation.string("title"))
                    }
                }
            }
        }
    }

    private fun JsonObject.string(key: String) = (get(key) as? JsonPrimitive)?.takeIf { it.isString }?.content

    // vLLM uses reasoning; older servers and other compatible APIs use reasoning_content.
    private fun JsonObject.reasoningText(): String? =
        get("reasoning")?.jsonPrimitive?.contentOrNull
            ?: get("reasoning_content")?.jsonPrimitive?.contentOrNull

    protected suspend fun executePost(path: String, payload: JsonObject, cacheKey: String? = null): Response {
        val token = obtainAccessToken()
        val url = endpoint.newBuilder().addPathSegments(path).build()
        val request = Request.Builder()
            .url(url)
            .headers(headers)
            .header("Authorization", "Bearer $token")
            .apply { if (cacheKeyHeader != null && cacheKey != null) header(cacheKeyHeader, cacheKey) }
            .post(payload.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()
        return executeCall(request)
    }

    protected suspend fun executeGet(path: String): Response {
        val token = obtainAccessToken()
        val url = endpoint.newBuilder().addPathSegments(path).build()
        val request = Request.Builder()
            .url(url)
            .headers(headers)
            .header("Authorization", "Bearer $token")
            .get()
            .build()
        return executeCall(request)
    }

    private suspend fun obtainAccessToken(): String = try {
        tokenProvider.accessToken().also {
            require(it.isNotBlank() && it.all { char -> char.code in 33..126 }) { "Invalid access token" }
        }
    } catch (error: CancellationException) {
        throw error
    } catch (error: Exception) {
        throw providerError(ProviderErrorKind.AUTHENTICATION, "Unable to obtain a valid access token", error)
    }

    private suspend fun executeCall(request: Request): Response = try {
        httpClient.newCall(request).await()
    } catch (error: IOException) {
        throw providerError(ProviderErrorKind.NETWORK, error.message ?: "Network request failed", error)
    }

    private fun responseBody(response: Response): String {
        val body = response.body.string()
        if (!response.isSuccessful) throw httpError(response, body)
        return body
    }

    private fun httpError(response: Response, body: String): ProviderException {
        val errorElement = runCatching {
            json.parseToJsonElement(body).jsonObject["error"]?.takeUnless { it is JsonNull }
        }.getOrNull()
        val requestId = response.header("x-request-id")
        if (errorElement != null) {
            return payloadError(
                errorElement = errorElement,
                httpStatus = response.code,
                requestId = requestId,
                fallbackMessage = "Provider returned HTTP ${response.code}",
            )
        }
        return ProviderException(
            provider = id,
            kind = statusCodeToErrorKind(response.code),
            message = "Provider returned HTTP ${response.code}",
            statusCode = response.code,
            requestId = requestId,
        )
    }

    protected fun payloadError(
        errorElement: JsonElement,
        httpStatus: Int? = null,
        requestId: String? = null,
        fallbackMessage: String = "Provider returned an error",
    ): ProviderException {
        if (errorElement !is JsonObject) {
            val text = (errorElement as? JsonPrimitive)?.contentOrNull ?: errorElement.toString()
            return ProviderException(
                provider = id,
                kind = statusCodeToErrorKind(httpStatus),
                message = text.ifBlank { fallbackMessage },
                statusCode = httpStatus,
                requestId = requestId,
            )
        }
        val codePrimitive = errorElement["code"] as? JsonPrimitive
        val numericCode = codePrimitive?.intOrNull ?: codePrimitive?.contentOrNull?.toIntOrNull()
        val stringCode = codePrimitive?.contentOrNull
        val typeCode = (errorElement["type"] as? JsonPrimitive)?.contentOrNull
        val effectiveStatus = httpStatus ?: numericCode
        val numericKind = numericCode?.let(::statusCodeToErrorKind)?.takeUnless { it == ProviderErrorKind.UNKNOWN }
        val httpKind = httpStatus?.takeIf { it >= 400 }?.let(::statusCodeToErrorKind)?.takeUnless { it == ProviderErrorKind.UNKNOWN }
        val kind = numericKind
            ?: httpKind
            ?: stringCodeToErrorKind(stringCode)
            ?: stringCodeToErrorKind(typeCode)
            ?: ProviderErrorKind.UNKNOWN
        val baseMessage = (errorElement["message"] as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
            ?: fallbackMessage
        val metadata = errorElement["metadata"]?.takeUnless { it is JsonNull } as? JsonObject
        val providerName = (metadata?.get("provider_name") as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
        val rawDetail = metadata?.get("raw")?.let { raw ->
            when (raw) {
                is JsonPrimitive -> raw.contentOrNull
                is JsonNull -> null
                else -> raw.toString()
            }
        }?.takeIf { it.isNotBlank() }

        val fullMessage = buildString {
            append(baseMessage)
            if (providerName != null) append(" [provider=").append(providerName).append(']')
            if (rawDetail != null && rawDetail != baseMessage) append(": ").append(rawDetail)
        }
        return ProviderException(
            provider = id,
            kind = kind,
            message = fullMessage,
            statusCode = effectiveStatus,
            requestId = requestId,
        )
    }

    protected fun statusCodeToErrorKind(statusCode: Int?): ProviderErrorKind = when (statusCode) {
        400, 422 -> ProviderErrorKind.INVALID_REQUEST
        401 -> ProviderErrorKind.AUTHENTICATION
        402, 403 -> ProviderErrorKind.PERMISSION
        404 -> ProviderErrorKind.NOT_FOUND
        408 -> ProviderErrorKind.TIMEOUT
        429 -> ProviderErrorKind.RATE_LIMIT
        in 500..599 -> ProviderErrorKind.PROVIDER_UNAVAILABLE
        else -> ProviderErrorKind.UNKNOWN
    }

    private fun stringCodeToErrorKind(code: String?): ProviderErrorKind? = when (code?.lowercase()) {
        "invalid_request_error", "invalid_argument", "bad_request", "context_length_exceeded" ->
            ProviderErrorKind.INVALID_REQUEST
        "authentication_error", "invalid_api_key", "unauthorized" ->
            ProviderErrorKind.AUTHENTICATION
        "permission_error", "insufficient_quota", "insufficient_credits", "payment_required", "forbidden" ->
            ProviderErrorKind.PERMISSION
        "not_found", "model_not_found" ->
            ProviderErrorKind.NOT_FOUND
        "rate_limit_exceeded", "rate_limit" ->
            ProviderErrorKind.RATE_LIMIT
        "timeout", "request_timeout" ->
            ProviderErrorKind.TIMEOUT
        "server_error", "service_unavailable", "overloaded", "bad_gateway", "upstream_error" ->
            ProviderErrorKind.PROVIDER_UNAVAILABLE
        else -> null
    }

    protected fun providerError(kind: ProviderErrorKind, message: String, cause: Throwable? = null) =
        ProviderException(id, kind, message, cause = cause)

    protected open fun parseUsage(value: JsonObject?): Usage {
        val promptDetails = value?.get("prompt_tokens_details")?.takeUnless { it is JsonNull }?.jsonObject
        val completionDetails = value?.get("completion_tokens_details")?.takeUnless { it is JsonNull }?.jsonObject
        return Usage(
            inputTokens = value?.get("prompt_tokens")?.jsonPrimitive?.longOrNull,
            cacheReadInputTokens = promptDetails?.get("cached_tokens")?.jsonPrimitive?.longOrNull,
            cacheWriteInputTokens = promptDetails?.get("cache_write_tokens")?.jsonPrimitive?.longOrNull,
            outputTokens = value?.get("completion_tokens")?.jsonPrimitive?.longOrNull,
            reasoningTokens = completionDetails?.get("reasoning_tokens")?.jsonPrimitive?.longOrNull,
        )
    }

    private fun Response.toRateLimits(): RateLimits? {
        val limits = RateLimits(
            requestLimit = header("x-ratelimit-limit-requests")?.toLongOrNull(),
            tokenLimit = header("x-ratelimit-limit-tokens")?.toLongOrNull(),
            remainingRequests = header("x-ratelimit-remaining-requests")?.toLongOrNull(),
            remainingTokens = header("x-ratelimit-remaining-tokens")?.toLongOrNull(),
            resetRequests = header("x-ratelimit-reset-requests"),
            resetTokens = header("x-ratelimit-reset-tokens"),
        )
        return limits.takeUnless { value ->
            value.requestLimit == null && value.tokenLimit == null &&
                value.remainingRequests == null && value.remainingTokens == null &&
                value.resetRequests == null && value.resetTokens == null
        }
    }

    protected fun parseArguments(value: String): JsonObject {
        if (value.isBlank()) return JsonObject(emptyMap())
        return runCatching {
            json.parseToJsonElement(value).jsonObject
        }.getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Tool arguments were not a JSON object", it) }
    }

    private inner class MutableToolCall(
        var id: String? = null,
        var name: String? = null,
        val arguments: StringBuilder = StringBuilder(),
    ) {
        fun toContentPart() = ContentPart.ToolCall(
            requireNotNull(id) { "Streaming tool call had no ID" },
            requireNotNull(name) { "Streaming tool call had no name" },
            parseArguments(arguments.toString()),
        )
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        private val DEFAULT_JSON = Json { ignoreUnknownKeys = true }
        val DEFAULT_CAPABILITIES = setOf(
            Capability.CHAT,
            Capability.STREAMING,
            Capability.STREAMING_TOOL_CALLS,
            Capability.STRUCTURED_OUTPUT,
            Capability.JSON_OUTPUT,
            Capability.TOOLS,
            Capability.IMAGE_INPUT,
            Capability.AUDIO_INPUT,
            Capability.EMBEDDINGS,
            Capability.MODEL_CATALOG,
        )
    }
}

private suspend fun Call.await(): Response = suspendCancellableCoroutine { continuation ->
    continuation.invokeOnCancellation { cancel() }
    enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            if (continuation.isActive) continuation.resumeWithException(e)
        }

        override fun onResponse(call: Call, response: Response) {
            continuation.resume(response) { _, value, _ -> value.close() }
        }
    })
}

private fun ContentSource.asUrl(): String = when (this) {
    is ContentSource.Url -> url
    is ContentSource.Base64 -> "data:$mediaType;base64,$data"
}

private fun String?.toFinishReason(): FinishReason = when (this) {
    "stop" -> FinishReason.STOP
    "length" -> FinishReason.MAX_TOKENS
    "tool_calls", "function_call" -> FinishReason.TOOL_CALLS
    "content_filter" -> FinishReason.CONTENT_FILTER
    null -> FinishReason.UNKNOWN
    else -> FinishReason.UNKNOWN
}

private fun JsonArray?.orEmpty(): JsonArray = this ?: JsonArray(emptyList())

private fun withCacheBreakpoint(message: JsonObject): JsonObject {
    require("tool_calls" !in message) { "OpenAI-format breakpoints require content, not tool calls" }
    val content = message["content"]
    val parts = when (content) {
        is JsonPrimitive -> {
            require(content.isString && content.content.isNotBlank()) { "Cache breakpoint requires nonempty content" }
            listOf(buildJsonObject { put("type", "text"); put("text", content.content) })
        }
        is JsonArray -> content.map { it.jsonObject }
        else -> error("Cache breakpoint requires content")
    }
    require(parts.isNotEmpty()) { "Cache breakpoint requires content" }
    val last = JsonObject(parts.last() + ("prompt_cache_breakpoint" to buildJsonObject { put("mode", "explicit") }))
    return JsonObject(message + ("content" to JsonArray(parts.dropLast(1) + last)))
}
