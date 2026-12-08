package org.tekfive.polyglot

/**
 * Shared validation for batch submission used by both [PolyglotClient] and direct [BatchProvider]
 * adapter calls.
 */
fun List<BatchItem>.validateForBatch(provider: ModelProvider) {
    require(isNotEmpty()) { "Batch items must not be empty" }
    if (Capability.BATCH !in provider.capabilities) {
        throw UnsupportedCapabilityException(provider.id, Capability.BATCH)
    }
    val seenIds = HashSet<String>(size)
    for (item in this) {
        require(seenIds.add(item.id)) { "Duplicate batch item ID: '${item.id}'" }
        require(item.request.target.provider == provider.id) {
            "Batch item '${item.id}' targets provider '${item.request.target.provider}', expected '${provider.id}'"
        }
        val speed = item.request.options.inferenceSpeed
        require(speed == null || speed == InferenceSpeed.STANDARD) {
            "Batch item '${item.id}' cannot request inference speed $speed; batch requests do not support priority serving"
        }
        item.request.validateChatCapabilities(provider, streaming = false)
    }
}

/** Verifies [this] handle belongs to [expected]. */
fun BatchHandle.requireProvider(expected: ProviderId) {
    require(provider == expected) {
        "Batch handle provider '$provider' does not match expected provider '$expected'"
    }
}

internal fun ChatRequest.validateChatCapabilities(provider: ModelProvider, streaming: Boolean = false) {
    validateCaching(provider)
    validateInferenceSpeed(provider)
    validateWebSearch(provider)
    val required = buildSet {
        add(Capability.CHAT)
        if (streaming) add(Capability.STREAMING)
        if (tools.isNotEmpty() || caching?.cachedContent?.toolNames?.isNotEmpty() == true) {
            add(Capability.TOOLS)
            if (streaming) add(Capability.STREAMING_TOOL_CALLS)
        }
        if (responseFormat is ResponseFormat.JsonSchema) add(Capability.STRUCTURED_OUTPUT)
        if (responseFormat == ResponseFormat.Json) add(Capability.JSON_OUTPUT)
        if (options.reasoningEffort != null) add(Capability.REASONING)
        messages.flatMap { it.content }.forEach {
            when (it) {
                is ContentPart.Image -> add(Capability.IMAGE_INPUT)
                is ContentPart.Document -> add(Capability.DOCUMENT_INPUT)
                is ContentPart.Audio -> add(Capability.AUDIO_INPUT)
                else -> Unit
            }
        }
    }
    required.firstOrNull { it !in provider.capabilities }?.let {
        throw UnsupportedCapabilityException(provider.id, it)
    }
}
