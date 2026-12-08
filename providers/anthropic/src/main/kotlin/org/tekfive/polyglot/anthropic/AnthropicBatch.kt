package org.tekfive.polyglot.anthropic

import com.anthropic.client.AnthropicClient
import com.anthropic.core.jsonMapper
import com.anthropic.models.ErrorObject
import com.anthropic.models.messages.batches.BatchCreateParams
import com.anthropic.models.messages.batches.MessageBatch
import com.anthropic.models.messages.batches.MessageBatchIndividualResponse
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchResult
import org.tekfive.polyglot.BatchState
import org.tekfive.polyglot.BatchStatus
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.requireProvider
import org.tekfive.polyglot.validateForBatch

private val ANTHROPIC_CUSTOM_ID_REGEX = Regex("^[a-zA-Z0-9_-]{1,64}$")

internal suspend fun AnthropicProvider.submitAnthropicBatch(
    client: AnthropicClient,
    items: List<BatchItem>,
): BatchHandle {
    items.validateForBatch(this)
    val mapper = jsonMapper()
    val requests = items.map { item ->
        require(ANTHROPIC_CUSTOM_ID_REGEX.matches(item.id)) {
            "Anthropic batch item ID '${item.id}' must match ^[a-zA-Z0-9_-]{1,64}$"
        }
        val messageParams = item.request.toSdk()
        val batchItemParams = mapper.readValue(
            mapper.writeValueAsBytes(messageParams._body()),
            BatchCreateParams.Request.Params::class.java,
        )
        BatchCreateParams.Request.builder()
            .customId(item.id)
            .params(batchItemParams)
            .build()
    }

    return withContext(Dispatchers.IO) {
        val batch = sdkCall {
            client.messages().batches().create(
                BatchCreateParams.builder()
                    .requests(requests)
                    .build(),
            )
        }
        BatchHandle(id, batch.id())
    }
}

internal suspend fun AnthropicProvider.retrieveAnthropicBatchStatus(
    client: AnthropicClient,
    handle: BatchHandle,
): BatchStatus {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        sdkCall { client.messages().batches().retrieve(handle.id) }.toBatchStatus()
    }
}

internal suspend fun AnthropicProvider.fetchAnthropicBatchResults(
    client: AnthropicClient,
    handle: BatchHandle,
): List<BatchResult> {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        sdkCall { client.messages().batches().resultsStreaming(handle.id) }.use { stream ->
            val results = mutableListOf<BatchResult>()
            val iterator = stream.stream().iterator()
            while (sdkCall { iterator.hasNext() }) {
                val item = sdkCall { iterator.next() }
                results += toBatchResult(item)
            }
            results
        }
    }
}

internal suspend fun AnthropicProvider.cancelAnthropicBatch(
    client: AnthropicClient,
    handle: BatchHandle,
): BatchStatus {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        sdkCall { client.messages().batches().cancel(handle.id) }.toBatchStatus()
    }
}

internal suspend fun AnthropicProvider.deleteAnthropicBatch(
    client: AnthropicClient,
    handle: BatchHandle,
) {
    handle.requireProvider(id)
    withContext(Dispatchers.IO) {
        try {
            sdkCall { client.messages().batches().delete(handle.id) }
        } catch (error: ProviderException) {
            if (error.kind != ProviderErrorKind.NOT_FOUND) throw error
        }
    }
}

private fun MessageBatch.toBatchStatus(): BatchStatus {
    val providerStatus = processingStatus().asString()
    val requestCounts = requestCounts()
    val state = when (providerStatus) {
        "in_progress" -> BatchState.RUNNING
        "canceling" -> BatchState.CANCELLED
        "ended" -> when {
            requestCounts.succeeded() > 0L -> BatchState.COMPLETED
            requestCounts.canceled() > 0L && requestCounts.errored() == 0L && requestCounts.expired() == 0L -> BatchState.CANCELLED
            requestCounts.expired() > 0L && requestCounts.errored() == 0L && requestCounts.canceled() == 0L -> BatchState.EXPIRED
            requestCounts.errored() > 0L -> BatchState.FAILED
            else -> BatchState.COMPLETED
        }
        else -> BatchState.RUNNING
    }
    val counts = mapOf(
        "processing" to requestCounts.processing(),
        "succeeded" to requestCounts.succeeded(),
        "errored" to requestCounts.errored(),
        "canceled" to requestCounts.canceled(),
        "expired" to requestCounts.expired(),
    )
    val metadata = buildMap {
        providerStatus.takeIf { it.isNotBlank() }?.let { put("providerStatus", it) }
        resultsUrl().orElse(null)?.takeIf { it.isNotBlank() }?.let { put("resultsUrl", it) }
        _expiresAt().asKnown().orElse(null)?.let { put("expiresAt", it.toString()) }
        endedAt().orElse(null)?.let { put("endedAt", it.toString()) }
    }
    return BatchStatus(
        handle = BatchHandle(AnthropicProvider.ID, id()),
        state = state,
        counts = counts,
        metadata = metadata,
    )
}

private fun AnthropicProvider.toBatchResult(item: MessageBatchIndividualResponse): BatchResult {
    val customId = item.customId()
    val result = item.result()
    return when {
        result.isSucceeded() -> {
            val message = result.asSucceeded().message()
            val modelName = message._model().asKnown().orElse(null)?.asString()?.takeIf { it.isNotBlank() } ?: "unknown"
            BatchResult(
                id = customId,
                response = message.toPolyglot(
                    target = ModelTarget(AnthropicProvider.ID, modelName),
                    parseStructuredOutput = ::parseBatchStructuredOutput,
                ),
            )
        }
        result.isErrored() -> {
            val errorResponse = result.asErrored().error()
            val errorObj = errorResponse.error()
            val requestId = errorResponse.requestId().orElse(null)?.takeIf { it.isNotBlank() }
            val message = runCatching { errorObj.message() }.getOrNull()?.takeIf { it.isNotBlank() }
                ?: "Anthropic batch item failed"
            BatchResult(
                id = customId,
                error = ProviderException(
                    provider = AnthropicProvider.ID,
                    kind = errorObj.toProviderErrorKind(),
                    message = message,
                    requestId = requestId,
                ),
            )
        }
        result.isCanceled() -> BatchResult(
            id = customId,
            error = ProviderException(
                provider = AnthropicProvider.ID,
                kind = ProviderErrorKind.UNKNOWN,
                message = "Batch item was cancelled",
            ),
        )
        result.isExpired() -> BatchResult(
            id = customId,
            error = ProviderException(
                provider = AnthropicProvider.ID,
                kind = ProviderErrorKind.TIMEOUT,
                message = "Batch item expired before completion",
            ),
        )
        else -> BatchResult(
            id = customId,
            error = ProviderException(
                provider = AnthropicProvider.ID,
                kind = ProviderErrorKind.INVALID_RESPONSE,
                message = "Unknown Anthropic batch result type",
            ),
        )
    }
}

private fun ErrorObject.toProviderErrorKind(): ProviderErrorKind = when {
    isInvalidRequestError() -> ProviderErrorKind.INVALID_REQUEST
    isAuthenticationError() -> ProviderErrorKind.AUTHENTICATION
    isPermissionError() || isBillingError() -> ProviderErrorKind.PERMISSION
    isNotFoundError() -> ProviderErrorKind.NOT_FOUND
    isRateLimitError() -> ProviderErrorKind.RATE_LIMIT
    isTimeoutError() -> ProviderErrorKind.TIMEOUT
    isOverloadedError() || isApiError() -> ProviderErrorKind.PROVIDER_UNAVAILABLE
    else -> ProviderErrorKind.UNKNOWN
}

private fun parseBatchStructuredOutput(text: String): JsonElement? {
    val trimmed = text.trim()
    if (trimmed.isEmpty() || (!trimmed.startsWith("{") && !trimmed.startsWith("["))) return null
    val parsed = runCatching { AnthropicProvider.JSON.parseToJsonElement(trimmed) }.getOrNull() ?: return null
    return parsed.takeIf { it is JsonObject || it is JsonArray }
}
