package org.tekfive.polyglot.openai

import com.fasterxml.jackson.databind.JsonNode
import com.openai.client.OpenAIClient
import com.openai.core.MultipartField
import com.openai.core.jsonMapper
import com.openai.models.batches.Batch
import com.openai.models.batches.BatchCreateParams
import com.openai.models.chat.completions.ChatCompletion
import com.openai.models.files.FileCreateParams
import com.openai.models.files.FilePurpose
import com.openai.models.responses.Response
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
import java.io.ByteArrayInputStream
import java.io.InputStream

internal suspend fun OpenAiProvider.submitOpenAiBatch(
    client: OpenAIClient,
    items: List<BatchItem>,
): BatchHandle {
    items.validateForBatch(this)
    val usesResponses = items.first().request.usesResponsesApi()
    require(items.all { it.request.usesResponsesApi() == usesResponses }) {
        "OpenAI batches cannot mix /v1/chat/completions and /v1/responses requests in the same batch"
    }
    val endpoint = if (usesResponses) {
        BatchCreateParams.Endpoint.V1_RESPONSES
    } else {
        BatchCreateParams.Endpoint.V1_CHAT_COMPLETIONS
    }
    val endpointPath = endpoint.asString()
    val mapper = jsonMapper()
    val jsonl = buildString {
        for (item in items) {
            val body: Any = if (usesResponses) {
                item.request.toResponsesParams(this@submitOpenAiBatch)._body()
            } else {
                item.request.toSdk()._body()
            }
            val row = linkedMapOf(
                "custom_id" to item.id,
                "method" to "POST",
                "url" to endpointPath,
                "body" to body,
            )
            append(mapper.writeValueAsString(row))
            append('\n')
        }
    }

    return withContext(Dispatchers.IO) {
        val bytes = jsonl.toByteArray(Charsets.UTF_8)
        val file = sdkCall {
            client.files().create(
                FileCreateParams.builder()
                    .file(
                        MultipartField.builder<InputStream>()
                            .value(ByteArrayInputStream(bytes))
                            .filename("batch.jsonl")
                            .contentType("application/jsonl")
                            .build(),
                    )
                    .purpose(FilePurpose.BATCH)
                    .build(),
            )
        }
        val batch = sdkCall {
            client.batches().create(
                BatchCreateParams.builder()
                    .inputFileId(file.id())
                    .endpoint(endpoint)
                    .completionWindow(BatchCreateParams.CompletionWindow._24H)
                    .build(),
            )
        }
        BatchHandle(id, batch.id())
    }
}

internal suspend fun OpenAiProvider.retrieveOpenAiBatchStatus(
    client: OpenAIClient,
    handle: BatchHandle,
): BatchStatus {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        sdkCall { client.batches().retrieve(handle.id) }.toBatchStatus()
    }
}

internal suspend fun OpenAiProvider.fetchOpenAiBatchResults(
    client: OpenAIClient,
    handle: BatchHandle,
): List<BatchResult> {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        val batch = sdkCall { client.batches().retrieve(handle.id) }
        val isResponses = batch.endpoint() == BatchCreateParams.Endpoint.V1_RESPONSES.asString()
        val fallbackModel = batch.model().orElse(null)?.takeIf { it.isNotBlank() } ?: "unknown"
        val results = mutableListOf<BatchResult>()
        val seenIds = linkedSetOf<String>()

        val outputFileId = batch.outputFileId().orElse(null)?.takeIf { it.isNotBlank() }
        if (outputFileId != null) {
            readOpenAiBatchFile(client, outputFileId, isResponses, fallbackModel, results, seenIds)
        }

        val errorFileId = batch.errorFileId().orElse(null)?.takeIf { it.isNotBlank() }
        if (errorFileId != null && errorFileId != outputFileId) {
            readOpenAiBatchFile(client, errorFileId, isResponses, fallbackModel, results, seenIds)
        }

        results
    }
}

internal suspend fun OpenAiProvider.cancelOpenAiBatch(
    client: OpenAIClient,
    handle: BatchHandle,
): BatchStatus {
    handle.requireProvider(id)
    return withContext(Dispatchers.IO) {
        sdkCall { client.batches().cancel(handle.id) }.toBatchStatus()
    }
}

internal suspend fun OpenAiProvider.deleteOpenAiBatch(
    client: OpenAIClient,
    handle: BatchHandle,
) {
    handle.requireProvider(id)
    withContext(Dispatchers.IO) {
        val batch = try {
            sdkCall { client.batches().retrieve(handle.id) }
        } catch (error: ProviderException) {
            if (error.kind == ProviderErrorKind.NOT_FOUND) return@withContext
            throw error
        }
        val fileIds = linkedSetOf<String>()
        batch.inputFileId().takeIf { it.isNotBlank() }?.let(fileIds::add)
        batch.outputFileId().orElse(null)?.takeIf { it.isNotBlank() }?.let(fileIds::add)
        batch.errorFileId().orElse(null)?.takeIf { it.isNotBlank() }?.let(fileIds::add)

        for (fileId in fileIds) {
            try {
                sdkCall { client.files().delete(fileId) }
            } catch (error: ProviderException) {
                if (error.kind != ProviderErrorKind.NOT_FOUND) throw error
            }
        }
    }
}

private fun OpenAiProvider.readOpenAiBatchFile(
    client: OpenAIClient,
    fileId: String,
    isResponses: Boolean,
    fallbackModel: String,
    results: MutableList<BatchResult>,
    seenIds: MutableSet<String>,
) {
    val mapper = jsonMapper()
    sdkCall { client.files().content(fileId) }.use { httpResponse ->
        httpResponse.body().bufferedReader(Charsets.UTF_8).useLines { lines ->
            for (rawLine in lines) {
                val line = rawLine.trim()
                if (line.isEmpty()) continue
                val root = try {
                    mapper.readTree(line)
                } catch (error: Exception) {
                    throw ProviderException(
                        OpenAiProvider.ID,
                        ProviderErrorKind.INVALID_RESPONSE,
                        "Failed to parse OpenAI batch JSONL line",
                        cause = error,
                    )
                }
                val customId = root.get("custom_id")?.takeIf { it.isTextual }?.asText()?.takeIf { it.isNotBlank() }
                    ?: throw ProviderException(
                        OpenAiProvider.ID,
                        ProviderErrorKind.INVALID_RESPONSE,
                        "OpenAI batch result line missing custom_id",
                    )
                if (!seenIds.add(customId)) continue
                results += parseOpenAiBatchRow(root, customId, isResponses, fallbackModel)
            }
        }
    }
}

private fun OpenAiProvider.parseOpenAiBatchRow(
    root: JsonNode,
    customId: String,
    isResponses: Boolean,
    fallbackModel: String,
): BatchResult {
    val responseNode = root.get("response")?.takeUnless { it.isNull }
    val errorNode = root.get("error")?.takeUnless { it.isNull }
    val statusCode = responseNode?.get("status_code")?.takeIf { it.isInt }?.asInt()
    val requestId = responseNode?.get("request_id")?.takeIf { it.isTextual }?.asText()?.takeIf { it.isNotBlank() }

    if (errorNode != null) {
        val code = errorNode.get("code")?.takeIf { it.isTextual }?.asText()
        val message = errorNode.get("message")?.takeIf { it.isTextual }?.asText()?.takeIf { it.isNotBlank() }
            ?: "OpenAI batch item failed"
        val kind = statusCode?.toOpenAiErrorKind() ?: code.toBatchErrorKind()
        return BatchResult(
            id = customId,
            error = ProviderException(OpenAiProvider.ID, kind, message, statusCode = statusCode, requestId = requestId),
        )
    }

    if (responseNode == null) {
        return BatchResult(
            id = customId,
            error = ProviderException(
                OpenAiProvider.ID,
                ProviderErrorKind.INVALID_RESPONSE,
                "OpenAI batch item contained neither response nor error",
            ),
        )
    }

    if (statusCode == null || statusCode !in 200..299) {
        val bodyError = responseNode.path("body").path("error")
        val code = bodyError.get("code")?.takeIf { it.isTextual }?.asText()
        val message = bodyError.get("message")?.takeIf { it.isTextual }?.asText()?.takeIf { it.isNotBlank() }
            ?: "OpenAI batch item failed with HTTP ${statusCode ?: "unknown"}"
        val kind = statusCode?.toOpenAiErrorKind() ?: code.toBatchErrorKind()
        return BatchResult(
            id = customId,
            error = ProviderException(OpenAiProvider.ID, kind, message, statusCode = statusCode, requestId = requestId),
        )
    }

    val bodyNode = responseNode.get("body")?.takeUnless { it.isNull }
        ?: return BatchResult(
            id = customId,
            error = ProviderException(
                OpenAiProvider.ID,
                ProviderErrorKind.INVALID_RESPONSE,
                "OpenAI batch item response missing body",
                statusCode = statusCode,
                requestId = requestId,
            ),
        )

    return try {
        val mapper = jsonMapper()
        val chatResponse = if (isResponses) {
            val response = mapper.treeToValue(bodyNode, Response::class.java)
            val modelName = response._model().asKnown().orElse(null)?.modelName()?.takeIf { it.isNotBlank() }
                ?: fallbackModel
            response.toPolyglot(ModelTarget(OpenAiProvider.ID, modelName), ::parseBatchStructuredOutput)
        } else {
            val completion = mapper.treeToValue(bodyNode, ChatCompletion::class.java)
            val modelName = completion._model().asKnown().orElse(null)?.takeIf { it.isNotBlank() }
                ?: fallbackModel
            completion.toPolyglot(ModelTarget(OpenAiProvider.ID, modelName), ::parseBatchStructuredOutput)
        }
        BatchResult(id = customId, response = chatResponse)
    } catch (error: ProviderException) {
        BatchResult(id = customId, error = error)
    } catch (error: Exception) {
        BatchResult(
            id = customId,
            error = ProviderException(
                OpenAiProvider.ID,
                ProviderErrorKind.INVALID_RESPONSE,
                "Failed to parse OpenAI batch response body: ${error.message}",
                statusCode = statusCode,
                requestId = requestId,
                cause = error,
            ),
        )
    }
}

private fun Batch.toBatchStatus(): BatchStatus {
    val providerStatus = status().asString()
    val state = when (providerStatus) {
        "validating" -> BatchState.QUEUED
        "in_progress", "finalizing" -> BatchState.RUNNING
        "completed" -> BatchState.COMPLETED
        "failed" -> BatchState.FAILED
        "expired" -> BatchState.EXPIRED
        "cancelling", "cancelled" -> BatchState.CANCELLED
        else -> BatchState.RUNNING
    }
    val counts = requestCounts().orElse(null)?.let {
        mapOf(
            "total" to it.total(),
            "completed" to it.completed(),
            "failed" to it.failed(),
        )
    } ?: emptyMap()
    val metadata = buildMap {
        endpoint().takeIf { it.isNotBlank() }?.let { put("endpoint", it) }
        inputFileId().takeIf { it.isNotBlank() }?.let { put("inputFileId", it) }
        outputFileId().orElse(null)?.takeIf { it.isNotBlank() }?.let { put("outputFileId", it) }
        errorFileId().orElse(null)?.takeIf { it.isNotBlank() }?.let { put("errorFileId", it) }
        providerStatus.takeIf { it.isNotBlank() }?.let { put("providerStatus", it) }
    }
    return BatchStatus(
        handle = BatchHandle(OpenAiProvider.ID, id()),
        state = state,
        counts = counts,
        metadata = metadata,
    )
}

private fun parseBatchStructuredOutput(text: String): JsonElement? {
    val trimmed = text.trim()
    if (trimmed.isEmpty() || (!trimmed.startsWith("{") && !trimmed.startsWith("["))) return null
    val parsed = runCatching { OpenAiProvider.JSON.parseToJsonElement(trimmed) }.getOrNull() ?: return null
    return parsed.takeIf { it is JsonObject || it is JsonArray }
}

private fun Int.toOpenAiErrorKind(): ProviderErrorKind = when (this) {
    400, 422 -> ProviderErrorKind.INVALID_REQUEST
    401 -> ProviderErrorKind.AUTHENTICATION
    403 -> ProviderErrorKind.PERMISSION
    404 -> ProviderErrorKind.NOT_FOUND
    408 -> ProviderErrorKind.TIMEOUT
    429 -> ProviderErrorKind.RATE_LIMIT
    in 500..599 -> ProviderErrorKind.PROVIDER_UNAVAILABLE
    else -> ProviderErrorKind.UNKNOWN
}

private fun String?.toBatchErrorKind(): ProviderErrorKind = when (this) {
    "batch_expired", "timeout" -> ProviderErrorKind.TIMEOUT
    "rate_limit_exceeded" -> ProviderErrorKind.RATE_LIMIT
    "invalid_request_error", "invalid_prompt" -> ProviderErrorKind.INVALID_REQUEST
    "server_error" -> ProviderErrorKind.PROVIDER_UNAVAILABLE
    else -> ProviderErrorKind.UNKNOWN
}
