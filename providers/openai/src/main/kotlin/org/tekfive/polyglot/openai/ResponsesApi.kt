package org.tekfive.polyglot.openai

import com.openai.client.OpenAIClient
import com.openai.core.jsonMapper
import com.openai.errors.OpenAIInvalidDataException
import com.openai.core.JsonValue
import com.openai.models.Reasoning
import com.openai.models.ReasoningEffort
import com.openai.models.ResponseFormatJsonObject
import com.openai.models.ResponsesModel
import com.openai.models.responses.*
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import org.tekfive.polyglot.*
import java.time.Duration

internal fun ChatRequest.toResponsesParams(provider: ModelProvider): ResponseCreateParams {
    validateCaching(provider)
    validateInferenceSpeed(provider)
    val search = requireNotNull(webSearch)
    require(search.blockedDomains.isEmpty()) { "OpenAI web search supports allowedDomains only" }
    require(options.stopSequences.isEmpty() && options.presencePenalty == null && options.frequencyPenalty == null) {
        "OpenAI Responses does not support stop sequences, presence penalty, or frequency penalty"
    }

    val builder = ResponseCreateParams.builder()
        .model(target.model)
        .inputOfResponse(messages.flatMapIndexed { index, message ->
            message.inputItems(index in caching?.messageBreakpoints.orEmpty())
        })
        .addTool(WebSearchTool.builder().type(WebSearchTool.Type.WEB_SEARCH).apply {
            if (search.allowedDomains.isNotEmpty()) {
                filters(WebSearchTool.Filters.builder().allowedDomains(search.allowedDomains).build())
            }
        }.build())
        .addInclude(ResponseIncludable.WEB_SEARCH_CALL_ACTION_SOURCES)
    search.maxUses?.let { builder.maxToolCalls(it.toLong()) }
    options.maxOutputTokens?.let { builder.maxOutputTokens(it.toLong()) }
    options.temperature?.let(builder::temperature)
    options.topP?.let(builder::topP)
    options.reasoningEffort?.let {
        builder.reasoning(Reasoning.builder().effort(ReasoningEffort.of(it.name.lowercase())).build())
    }
    options.inferenceSpeed?.let {
        val tier = if (it == InferenceSpeed.STANDARD) ResponseCreateParams.ServiceTier.DEFAULT else ResponseCreateParams.ServiceTier.FAST
        builder.serviceTier(tier)
    }
    caching?.let { cache ->
        cache.key?.let(builder::promptCacheKey)
        require(cache.ttl == null || cache.ttl == Duration.ofMinutes(30)) { "OpenAI cache TTL must be 30 minutes" }
        if (cache.ttl != null || cache.messageBreakpoints.isNotEmpty()) {
            builder.promptCacheOptions(ResponseCreateParams.PromptCacheOptions.builder().apply {
                mode(if (cache.messageBreakpoints.isEmpty()) {
                    ResponseCreateParams.PromptCacheOptions.Mode.IMPLICIT
                } else {
                    ResponseCreateParams.PromptCacheOptions.Mode.EXPLICIT
                })
                cache.ttl?.let { ttl(ResponseCreateParams.PromptCacheOptions.Ttl.of("30m")) }
            }.build())
        }
    }

    tools.forEach { tool ->
        builder.addTool(FunctionTool.builder().name(tool.name).description(tool.description)
            .parameters(FunctionTool.Parameters.builder().putAllAdditionalProperties(tool.inputSchema.sdkProperties()).build())
            .strict(true).build())
    }
    when (val choice = toolChoice) {
        ToolChoice.Auto -> builder.toolChoice(ToolChoiceOptions.AUTO)
        ToolChoice.None -> builder.toolChoice(ToolChoiceOptions.NONE)
        ToolChoice.Required -> builder.toolChoice(ToolChoiceOptions.REQUIRED)
        is ToolChoice.Named -> builder.toolChoice(ToolChoiceFunction.builder().name(choice.name).build())
        null -> Unit
    }
    when (val format = responseFormat) {
        ResponseFormat.Text -> Unit
        ResponseFormat.Json -> builder.text(ResponseTextConfig.builder().format(ResponseFormatJsonObject.builder().build()).build())
        is ResponseFormat.JsonSchema -> {
            val schema = ResponseFormatTextJsonSchemaConfig.builder()
                .name(format.name).strict(format.strict)
                .schema(ResponseFormatTextJsonSchemaConfig.Schema.builder().putAllAdditionalProperties(format.schema.sdkProperties()).build())
                .apply { format.description?.let(::description) }.build()
            builder.text(ResponseTextConfig.builder().format(schema).build())
        }
    }
    providerOptions.forEach { (key, value) -> builder.putAdditionalBodyProperty(key, value.toSdkJson()) }
    return builder.build()
}

private fun JsonObject.sdkProperties() = mapValues { it.value.toSdkJson() }

private fun JsonElement.toSdkJson() = JsonValue.fromJsonNode(jsonMapper().readTree(toString()))

private fun Message.inputItems(cached: Boolean): List<ResponseInputItem> = buildList {
    val pendingText = StringBuilder()
    fun addText(text: String, breakpoint: Boolean) {
        val message = EasyInputMessage.builder().role(EasyInputMessage.Role.of(role.name.lowercase()))
        if (breakpoint) {
            require(text.isNotBlank()) { "Cache breakpoints require nonempty text" }
            val input = ResponseInputText.builder().text(text)
                .promptCacheBreakpoint(ResponseInputText.PromptCacheBreakpoint.builder().build()).build()
            message.contentOfResponseInputMessageContentList(listOf(ResponseInputContent.ofInputText(input)))
        } else message.content(text)
        add(ResponseInputItem.ofEasyInputMessage(message.build()))
    }

    val portableContent = content.filterNot { it is ContentPart.ProviderData }
    portableContent.forEachIndexed { index, part ->
        val breakpoint = cached && index == portableContent.lastIndex
        when (part) {
            is ContentPart.Text -> {
                pendingText.append(part.text)
                if (portableContent.getOrNull(index + 1) !is ContentPart.Text) {
                    addText(pendingText.toString(), breakpoint)
                    pendingText.clear()
                }
            }
            is ContentPart.ToolCall -> {
                require(!breakpoint) { "OpenAI cache breakpoints require a content block" }
                add(ResponseInputItem.ofFunctionCall(ResponseFunctionToolCall.builder()
                    .callId(part.id).name(part.name).arguments(part.arguments.toString()).build()))
            }
            is ContentPart.ToolResult -> {
                val result = ResponseInputItem.FunctionCallOutput.builder().callId(part.callId)
                if (breakpoint) {
                    val input = ResponseInputTextContent.builder().text(part.result.toString())
                        .promptCacheBreakpoint(ResponseInputTextContent.PromptCacheBreakpoint.builder().build()).build()
                    result.outputOfResponseFunctionCallOutputItemList(listOf(ResponseFunctionCallOutputItem.ofInputText(input)))
                } else result.output(part.result.toString())
                add(ResponseInputItem.ofFunctionCallOutput(result.build()))
            }
            else -> throw IllegalArgumentException("OpenAI provider currently accepts text and tool content")
        }
    }
}

internal fun ChatRequest.usesResponsesApi(): Boolean = webSearch != null

internal fun Response.toPolyglot(request: ChatRequest): ChatResponse = toPolyglot(
    target = request.target,
    parseStructuredOutput = { text ->
        if (request.responseFormat != ResponseFormat.Text && text.isNotBlank()) {
            runCatching { Json.parseToJsonElement(text) }.getOrNull()
        } else null
    },
)

internal fun Response.toPolyglot(
    target: ModelTarget,
    parseStructuredOutput: (String) -> JsonElement?,
): ChatResponse = try {
    parseOutput(target, parseStructuredOutput)
} catch (error: OpenAIInvalidDataException) {
    throw ProviderException(OpenAiProvider.ID, ProviderErrorKind.INVALID_RESPONSE, "Invalid OpenAI response", cause = error)
}

internal fun ResponsesModel.modelName(): String = when {
    isString() -> asString()
    isChat() -> asChat().asString()
    isOnly() -> asOnly().asString()
    else -> _json().orElse(null)?.asString()?.orElse(null) ?: toString()
}

private fun Response.parseOutput(
    target: ModelTarget,
    parseStructuredOutput: (String) -> JsonElement?,
): ChatResponse {
    error().ifPresent { throw responseError(it.code().asString(), it.message()) }
    val sources = WebSourceCollector()
    val reasoning = StringBuilder()
    val content = buildList {
        for (item in output()) {
            when {
                item.isWebSearchCall() -> {
                    val action = item.asWebSearchCall()._action().asKnown().orElse(null) ?: continue
                    action.search().flatMap { it.sources() }.orElse(emptyList()).forEach {
                        sources.add(it.url(), it._additionalProperties()["title"]?.asString()?.orElse(null))
                    }
                    action.openPage().ifPresent { sources.add(it.url().orElse(null)) }
                    action.findInPage().ifPresent { sources.add(it.url()) }
                }
                item.isMessage() -> item.asMessage().content().forEach { part ->
                    part.outputText().ifPresent { output ->
                        add(ContentPart.Text(output.text()))
                        output._annotations().asKnown().orElse(emptyList()).forEach { annotation ->
                            annotation.urlCitation().ifPresent { sources.add(it.url(), it._title().asString().orElse(null)) }
                        }
                    }
                    part.refusal().ifPresent { add(ContentPart.Text(it.refusal())) }
                }
                item.isFunctionCall() -> {
                    val call = item.asFunctionCall()
                    val arguments = runCatching { Json.parseToJsonElement(call.arguments()).jsonObject }.getOrElse {
                        throw ProviderException(OpenAiProvider.ID, ProviderErrorKind.INVALID_RESPONSE, "Invalid function arguments", cause = it)
                    }
                    add(ContentPart.ToolCall(call.callId(), call.name(), arguments))
                }
                item.isReasoning() -> {
                    val itemReasoning = item.asReasoning()
                    itemReasoning.content().orElse(emptyList()).forEach { reasoning.append(it.text()) }
                    itemReasoning.summary().forEach { reasoning.append(it.text()) }
                }
            }
        }
    }
    val status = status().orElse(null)?.asString()
    val finishReason = when (status) {
        "failed", "cancelled" -> throw responseError(null, "OpenAI response $status")
        "incomplete" -> when (incompleteDetails().flatMap { it.reason() }.orElse(null)?.asString()) {
            "max_output_tokens" -> FinishReason.MAX_TOKENS
            "content_filter" -> FinishReason.CONTENT_FILTER
            else -> FinishReason.UNKNOWN
        }
        "completed" -> if (content.any { it is ContentPart.ToolCall }) FinishReason.TOOL_CALLS else FinishReason.STOP
        else -> FinishReason.UNKNOWN
    }
    val text = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }
    return ChatResponse(
        target = target,
        content = content,
        usage = usage().orElse(null)?.let {
            val inputDetails = it._inputTokensDetails().asKnown().orElse(null)
            val outputDetails = it._outputTokensDetails().asKnown().orElse(null)
            Usage(
                it.inputTokens(), it.outputTokens(),
                reasoningTokens = outputDetails?._reasoningTokens()?.asKnown()?.orElse(null),
                cacheReadInputTokens = inputDetails?._cachedTokens()?.asKnown()?.orElse(null),
                cacheWriteInputTokens = inputDetails?._cacheWriteTokens()?.asKnown()?.orElse(null),
            )
        } ?: Usage(),
        finishReason = finishReason,
        structuredOutput = parseStructuredOutput(text),
        providerMetadata = buildMap {
            put("requestId", id())
            serviceTier().ifPresent { put("serviceTier", it.asString()) }
        },
        reasoning = reasoning.toString().takeIf { it.isNotEmpty() },
        webSources = sources.toList(),
    )
}

internal fun streamResponses(client: OpenAIClient, request: ChatRequest, params: ResponseCreateParams): Flow<StreamEvent> = flow {
    sdkCall { client.responses().createStreaming(params) }.use { stream ->
        val events = stream.stream().iterator()
        while (sdkCall { events.hasNext() }) {
            val event = sdkCall { events.next() }
            when {
                event.isOutputTextDelta() -> emit(StreamEvent.TextDelta(event.asOutputTextDelta().delta()))
                event.isRefusalDelta() -> emit(StreamEvent.TextDelta(event.asRefusalDelta().delta()))
                event.isReasoningTextDelta() -> emit(StreamEvent.ReasoningDelta(event.asReasoningTextDelta().delta()))
                event.isReasoningSummaryTextDelta() -> emit(StreamEvent.ReasoningDelta(event.asReasoningSummaryTextDelta().delta()))
                event.isOutputItemAdded() -> {
                    val added = event.asOutputItemAdded()
                    added.item().functionCall().orElse(null)?.let {
                        emit(StreamEvent.ToolCallDelta(added.outputIndex().toInt(), it.callId(), it.name()))
                    }
                }
                event.isFunctionCallArgumentsDelta() -> {
                    val delta = event.asFunctionCallArgumentsDelta()
                    emit(StreamEvent.ToolCallDelta(delta.outputIndex().toInt(), argumentsDelta = delta.delta()))
                }
                event.isError() -> throw responseError(event.asError().code().orElse(null), event.asError().message())
                event.isFailed() -> {
                    val error = event.asFailed().response().error().orElse(null)
                    throw responseError(error?.code()?.asString(), error?.message() ?: "OpenAI response failed")
                }
                event.isCompleted() || event.isIncomplete() -> {
                    val result = if (event.isCompleted()) event.asCompleted().response() else event.asIncomplete().response()
                    emit(StreamEvent.Completed(sdkCall { result.toPolyglot(request) }))
                    return@flow
                }
            }
        }
        throw ProviderException(OpenAiProvider.ID, ProviderErrorKind.INVALID_RESPONSE, "OpenAI stream ended before a terminal response")
    }
}

private fun responseError(code: String?, message: String): ProviderException {
    val kind = when (code) {
        "server_error" -> ProviderErrorKind.PROVIDER_UNAVAILABLE
        "rate_limit_exceeded" -> ProviderErrorKind.RATE_LIMIT
        "invalid_prompt", "invalid_request_error" -> ProviderErrorKind.INVALID_REQUEST
        else -> ProviderErrorKind.UNKNOWN
    }
    return ProviderException(OpenAiProvider.ID, kind, message)
}
