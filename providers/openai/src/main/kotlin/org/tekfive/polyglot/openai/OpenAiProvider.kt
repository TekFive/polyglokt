package org.tekfive.polyglot.openai

import com.openai.client.OpenAIClient
import com.openai.client.okhttp.OpenAIOkHttpClient
import com.openai.core.JsonValue
import com.openai.errors.OpenAIException
import com.openai.errors.OpenAIServiceException
import com.openai.models.FunctionDefinition
import com.openai.models.FunctionParameters
import com.openai.models.ReasoningEffort as OpenAiReasoningEffort
import com.openai.models.ResponseFormatJsonObject
import com.openai.models.ResponseFormatJsonSchema
import com.openai.models.chat.completions.ChatCompletion
import com.openai.models.chat.completions.ChatCompletionContentPart
import com.openai.models.chat.completions.ChatCompletionContentPartText
import com.openai.models.chat.completions.ChatCompletionSystemMessageParam
import com.openai.models.chat.completions.ChatCompletionUserMessageParam
import com.openai.models.chat.completions.ChatCompletionAssistantMessageParam
import com.openai.models.chat.completions.ChatCompletionCreateParams
import com.openai.models.chat.completions.ChatCompletionMessageFunctionToolCall
import com.openai.models.chat.completions.ChatCompletionMessageToolCall
import com.openai.models.chat.completions.ChatCompletionNamedToolChoice
import com.openai.models.chat.completions.ChatCompletionToolChoiceOption
import com.openai.models.chat.completions.ChatCompletionToolMessageParam
import com.openai.models.embeddings.EmbeddingCreateParams
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.emitAll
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
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchProvider
import org.tekfive.polyglot.BatchResult
import org.tekfive.polyglot.BatchStatus
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatProvider
import org.tekfive.polyglot.validateWebSearch
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ChatResponse
import org.tekfive.polyglot.ContentPart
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
import org.tekfive.polyglot.Usage
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.validateInferenceSpeed
import org.tekfive.polyglot.validateCaching
import java.time.Duration

class OpenAiConfig(
    internal val apiKey: String,
    internal val baseUrl: String? = null,
    internal val organization: String? = null,
    internal val project: String? = null,
    internal val maxRetries: Int = 2,
) {
    init {
        require(apiKey.isNotBlank()) { "apiKey must not be blank" }
        require(maxRetries >= 0) { "maxRetries must not be negative" }
    }

    override fun toString() = "OpenAiConfig(apiKey=<redacted>, baseUrl=$baseUrl, organization=$organization, project=$project, maxRetries=$maxRetries)"
}

class OpenAiProvider private constructor(
    private val client: OpenAIClient,
) : ChatProvider, EmbeddingProvider, BatchProvider, ModelCatalogProvider, AutoCloseable {
    constructor(config: OpenAiConfig) : this(
        OpenAIOkHttpClient.builder()
            .apiKey(config.apiKey)
            .maxRetries(config.maxRetries)
            .apply {
                config.baseUrl?.let(::baseUrl)
                config.organization?.let(::organization)
                config.project?.let(::project)
            }
            .build(),
    )

    override val id = ID
    override val capabilities = CAPABILITIES

    override suspend fun complete(request: ChatRequest): ChatResponse = withContext(Dispatchers.IO) {
        request.validateWebSearch(this@OpenAiProvider)
        if (request.usesResponsesApi()) {
            sdkCall { client.responses().create(request.toResponsesParams(this@OpenAiProvider)).toPolyglot(request) }
        } else {
            sdkCall { client.chat().completions().create(request.toSdk()) }.toPolyglot(request)
        }
    }

    override fun stream(request: ChatRequest): Flow<StreamEvent> = flow {
        request.validateWebSearch(this@OpenAiProvider)
        if (request.usesResponsesApi()) {
            emitAll(streamResponses(client, request, request.toResponsesParams(this@OpenAiProvider)))
            return@flow
        }
        val text = StringBuilder()
        val toolCalls = linkedMapOf<Int, MutableToolCall>()
        var usage = Usage()
        var finishReason = FinishReason.UNKNOWN
        val metadata = mutableMapOf<String, String>()

        sdkCall { client.chat().completions().createStreaming(request.toSdk()) }.use { response ->
            val iterator = response.stream().iterator()
            while (iterator.hasNext()) {
                val chunk = iterator.next()
                chunk.serviceTier().orElse(null)?.let { metadata["serviceTier"] = it.asString() }
                chunk.usage().orElse(null)?.let { usage = it.toUsage() }
                for (choice in chunk.choices()) {
                    choice.finishReason().orElse(null)?.let { finishReason = it.asString().toFinishReason() }
                    val delta = choice.delta()
                    delta.content().orElse(null)?.let { content ->
                        text.append(content)
                        emit(StreamEvent.TextDelta(content))
                    }
                    delta.toolCalls().orElse(null)?.let { calls ->
                        for (call in calls) {
                            val index = call.index().toInt()
                            val accumulator = toolCalls.getOrPut(index) { MutableToolCall() }
                            call.id().orElse(null)?.let { accumulator.id = it }
                            val function = call.function().orElse(null)
                            function?.name()?.orElse(null)?.let { accumulator.name = it }
                            val arguments = function?.arguments()?.orElse(null)
                            arguments?.let { accumulator.arguments.append(it) }
                            emit(StreamEvent.ToolCallDelta(index, accumulator.id, accumulator.name, arguments))
                        }
                    }
                }
            }
        }

        emit(
            StreamEvent.Completed(
                ChatResponse(
                    request.target,
                    buildList {
                        if (text.isNotEmpty()) add(ContentPart.Text(text.toString()))
                        toolCalls.values.forEach { add(it.toContentPart()) }
                    },
                    usage,
                    finishReason,
                    providerMetadata = metadata.toMap(),
                ),
            ),
        )
    }.flowOn(Dispatchers.IO)

    override suspend fun embed(request: EmbeddingRequest): EmbeddingResponse = withContext(Dispatchers.IO) {
        val params = EmbeddingCreateParams.builder()
            .model(request.target.model)
            .inputOfArrayOfStrings(request.input)
            .apply { request.dimensions?.let { dimensions(it.toLong()) } }
            .build()
        val response = sdkCall { client.embeddings().create(params) }
        EmbeddingResponse(
            request.target,
            response.data().sortedBy { it.index() }.map { it.embedding().toFloatArray() },
            Usage(inputTokens = response.usage().promptTokens()),
        )
    }

    override suspend fun listModels(): List<ProviderModelInfo> = withContext(Dispatchers.IO) {
        sdkCall {
            client.models().list().autoPager().map { model ->
                ProviderModelInfo(
                    id = model.id(),
                    createdAt = model._created().asKnown().orElse(null),
                    expirationDate = model.shutdownDate().orElse(null)?.toString(),
                    ownedBy = model._ownedBy().asKnown().orElse(null)?.takeIf { it.isNotBlank() },
                )
            }
        }
    }

    override suspend fun submit(items: List<BatchItem>): BatchHandle = submitOpenAiBatch(client, items)

    override suspend fun status(handle: BatchHandle): BatchStatus = retrieveOpenAiBatchStatus(client, handle)

    override suspend fun results(handle: BatchHandle): List<BatchResult> = fetchOpenAiBatchResults(client, handle)

    override suspend fun cancel(handle: BatchHandle): BatchStatus = cancelOpenAiBatch(client, handle)

    override suspend fun delete(handle: BatchHandle) = deleteOpenAiBatch(client, handle)

    override fun close() = client.close()

    internal fun ChatRequest.toSdk(): ChatCompletionCreateParams {
        validateCaching(this@OpenAiProvider)
        validateInferenceSpeed(this@OpenAiProvider)
        val builder = ChatCompletionCreateParams.builder().model(target.model)
        caching?.let { cache ->
            cache.key?.let { builder.putAdditionalBodyProperty("prompt_cache_key", JsonValue.from(it)) }
            require(cache.ttl == null || cache.ttl == Duration.ofMinutes(30)) { "OpenAI cache TTL must be 30 minutes; legacy retention is available via providerOptions without typed caching" }
            if (cache.ttl != null || cache.messageBreakpoints.isNotEmpty()) {
                builder.putAdditionalBodyProperty("prompt_cache_options", JsonValue.from(buildMap {
                    put("mode", if (cache.messageBreakpoints.isEmpty()) "implicit" else "explicit")
                    cache.ttl?.let { put("ttl", "30m") }
                }))
            }
        }
        messages.forEachIndexed { index, message ->
            val cached = index in caching?.messageBreakpoints.orEmpty()
            require(!cached || message.content.none { it is ContentPart.ToolCall }) { "OpenAI cache breakpoints require a content block, not a tool call" }
            when (message.role) {
                MessageRole.SYSTEM -> if (cached) builder.addMessage(
                    ChatCompletionSystemMessageParam.builder().contentOfArrayOfContentParts(listOf(cachedText(message.textOnly()))).build(),
                ) else builder.addSystemMessage(message.textOnly())
                MessageRole.USER -> if (cached) builder.addMessage(
                    ChatCompletionUserMessageParam.builder().contentOfArrayOfContentParts(listOf(ChatCompletionContentPart.ofText(cachedText(message.textOnly())))).build(),
                ) else builder.addUserMessage(message.textOnly())
                MessageRole.ASSISTANT -> {
                    val sdkMessage = ChatCompletionAssistantMessageParam.builder()
                    if (cached) sdkMessage.contentOfArrayOfContentParts(listOf(
                        ChatCompletionAssistantMessageParam.Content.ChatCompletionRequestAssistantMessageContentPart.ofText(cachedText(message.text)),
                    )) else message.text.takeIf { it.isNotEmpty() }?.let(sdkMessage::content)
                    message.content.filterIsInstance<ContentPart.ToolCall>().forEach {
                        sdkMessage.addToolCall(it.toSdk())
                    }
                    builder.addMessage(sdkMessage.build())
                }
                MessageRole.TOOL -> message.content.filterIsInstance<ContentPart.ToolResult>().let { results -> results.forEachIndexed { resultIndex, result ->
                    builder.addMessage(
                        ChatCompletionToolMessageParam.builder()
                            .toolCallId(result.callId)
                            .apply {
                                if (cached && resultIndex == results.lastIndex) contentOfArrayOfContentParts(listOf(cachedText(result.result.toString())))
                                else content(result.result.toString())
                            }
                            .build(),
                    )
                } }
            }
        }
        options.inferenceSpeed?.let {
            builder.serviceTier(ChatCompletionCreateParams.ServiceTier.of(
                if (it == InferenceSpeed.STANDARD) "default" else "fast",
            ))
        }
        options.temperature?.let(builder::temperature)
        options.maxOutputTokens?.let { builder.maxCompletionTokens(it.toLong()) }
        options.topP?.let(builder::topP)
        options.presencePenalty?.let(builder::presencePenalty)
        options.frequencyPenalty?.let(builder::frequencyPenalty)
        if (options.stopSequences.isNotEmpty()) builder.stopOfStrings(options.stopSequences)
        options.reasoningEffort?.takeUnless { it == ReasoningEffort.NONE }?.let {
            builder.reasoningEffort(OpenAiReasoningEffort.of(it.name.lowercase()))
        }
        tools.forEach { tool ->
            val parameters = FunctionParameters.builder()
                .putAllAdditionalProperties(tool.inputSchema.mapValues { JsonValue.from(it.value.toAny()) })
                .build()
            builder.addFunctionTool(
                FunctionDefinition.builder()
                    .name(tool.name)
                    .description(tool.description)
                    .parameters(parameters)
                    .strict(true)
                    .build(),
            )
        }
        toolChoice?.let {
            when (it) {
                ToolChoice.Auto -> builder.toolChoice(ChatCompletionToolChoiceOption.Auto.AUTO)
                ToolChoice.None -> builder.toolChoice(ChatCompletionToolChoiceOption.Auto.NONE)
                ToolChoice.Required -> builder.toolChoice(ChatCompletionToolChoiceOption.Auto.REQUIRED)
                is ToolChoice.Named -> builder.toolChoice(
                    ChatCompletionNamedToolChoice.builder()
                        .function(ChatCompletionNamedToolChoice.Function.builder().name(it.name).build())
                        .build(),
                )
            }
        }
        if (responseFormat == ResponseFormat.Json) {
            builder.responseFormat(ResponseFormatJsonObject.builder().build())
        }
        (responseFormat as? ResponseFormat.JsonSchema)?.let { format ->
            val schema = ResponseFormatJsonSchema.JsonSchema.Schema.builder()
                .putAllAdditionalProperties(format.schema.mapValues { JsonValue.from(it.value.toAny()) })
                .build()
            builder.jsonSchemaResponseFormat(
                ResponseFormatJsonSchema.JsonSchema.builder()
                    .name(format.name)
                    .apply { format.description?.let(::description) }
                    .schema(schema)
                    .strict(format.strict)
                    .build(),
            )
        }
        providerOptions.forEach { (name, value) -> builder.putAdditionalBodyProperty(name, JsonValue.from(value.toAny())) }
        return builder.build()
    }

    private fun ChatCompletion.toPolyglot(request: ChatRequest): ChatResponse = toPolyglot(
        target = request.target,
        parseStructuredOutput = { text ->
            if (request.responseFormat != ResponseFormat.Text && text.isNotBlank()) {
                runCatching { JSON.parseToJsonElement(text) }.getOrNull()
            } else null
        },
    )

    internal fun ChatCompletion.toPolyglot(
        target: ModelTarget,
        parseStructuredOutput: (String) -> JsonElement?,
    ): ChatResponse {
        val choice = choices().firstOrNull()
            ?: throw providerError(ProviderErrorKind.INVALID_RESPONSE, "OpenAI returned no choices")
        val message = choice.message()
        val content = buildList {
            message.content().orElse(null)?.takeIf { it.isNotEmpty() }?.let { add(ContentPart.Text(it)) }
            message.toolCalls().orElse(emptyList()).forEach { tool ->
                if (tool.isFunction()) add(tool.asFunction().toContentPart())
            }
        }
        val text = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }
        return ChatResponse(
            target,
            content,
            usage().orElse(null)?.toUsage() ?: Usage(),
            choice.finishReason().asString().toFinishReason(),
            parseStructuredOutput(text),
            buildMap {
                put("requestId", id())
                serviceTier().orElse(null)?.let { put("serviceTier", it.asString()) }
            },
        )
    }

    private fun ChatCompletionMessageFunctionToolCall.toContentPart() = ContentPart.ToolCall(
        id(),
        function().name(),
        parseArguments(function().arguments()),
    )

    private fun ContentPart.ToolCall.toSdk() = ChatCompletionMessageFunctionToolCall.builder()
        .id(id)
        .function(
            ChatCompletionMessageFunctionToolCall.Function.builder()
                .name(name)
                .arguments(arguments.toString())
                .build(),
        )
        .build()

    private fun org.tekfive.polyglot.Message.textOnly(): String {
        require(content.all { it is ContentPart.Text }) { "OpenAI provider currently accepts text-only system and user messages" }
        return text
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

    private fun parseArguments(value: String): JsonObject = runCatching { JSON.parseToJsonElement(value).jsonObject }
        .getOrElse { throw providerError(ProviderErrorKind.INVALID_RESPONSE, "Tool arguments were not a JSON object", it) }

    private fun providerError(kind: ProviderErrorKind, message: String, cause: Throwable? = null) =
        ProviderException(ID, kind, message, cause = cause)

    companion object {
        val ID = ProviderId("openai")
        val CAPABILITIES = setOf(
            Capability.INFERENCE_SPEED_STANDARD,
            Capability.INFERENCE_SPEED_FAST,
            Capability.PROMPT_CACHING,
            Capability.CACHE_KEY,
            Capability.CACHE_TTL,
            Capability.CACHE_BREAKPOINTS,
            Capability.CHAT,
            Capability.WEB_SEARCH,
            Capability.STREAMING,
            Capability.STREAMING_TOOL_CALLS,
            Capability.STRUCTURED_OUTPUT,
            Capability.JSON_OUTPUT,
            Capability.TOOLS,
            Capability.REASONING,
            Capability.EMBEDDINGS,
            Capability.BATCH,
            Capability.MODEL_CATALOG,
        )
        internal val JSON = Json { ignoreUnknownKeys = true }
    }
}

private fun com.openai.models.completions.CompletionUsage.toUsage() = Usage(
    promptTokens(),
    completionTokens(),
    completionTokensDetails().orElse(null)?.reasoningTokens()?.orElse(null),
    cacheReadInputTokens = promptTokensDetails().orElse(null)?.cachedTokens()?.orElse(null),
)

private fun String.toFinishReason() = when (this) {
    "stop" -> FinishReason.STOP
    "length" -> FinishReason.MAX_TOKENS
    "tool_calls", "function_call" -> FinishReason.TOOL_CALLS
    "content_filter" -> FinishReason.CONTENT_FILTER
    else -> FinishReason.UNKNOWN
}

internal inline fun <T> sdkCall(block: () -> T): T = try {
    block()
} catch (error: OpenAIException) {
    throw error.toProviderException()
}

internal fun OpenAIException.toProviderException(): ProviderException {
    val serviceError = this as? OpenAIServiceException
    val status = serviceError?.statusCode()
    val kind = when (status) {
        400, 422 -> ProviderErrorKind.INVALID_REQUEST
        401 -> ProviderErrorKind.AUTHENTICATION
        403 -> ProviderErrorKind.PERMISSION
        404 -> ProviderErrorKind.NOT_FOUND
        408 -> ProviderErrorKind.TIMEOUT
        429 -> ProviderErrorKind.RATE_LIMIT
        in 500..599 -> ProviderErrorKind.PROVIDER_UNAVAILABLE
        null -> ProviderErrorKind.NETWORK
        else -> ProviderErrorKind.UNKNOWN
    }
    return ProviderException(OpenAiProvider.ID, kind, message ?: "OpenAI request failed", status, cause = this)
}

private fun JsonElement.toAny(): Any? = when (this) {
    JsonNull -> null
    is JsonObject -> mapValues { it.value.toAny() }
    is JsonArray -> map { it.toAny() }
    is JsonPrimitive -> booleanOrNull ?: longOrNull ?: doubleOrNull ?: contentOrNull
}

private fun cachedText(text: String): ChatCompletionContentPartText {
    require(text.isNotBlank()) { "Cache breakpoints require nonempty text" }
    return ChatCompletionContentPartText.builder().text(text)
        .putAdditionalProperty("prompt_cache_breakpoint", JsonValue.from(mapOf("mode" to "explicit"))).build()
}
