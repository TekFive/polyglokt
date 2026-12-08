package org.tekfive.polyglot.gemini

import com.fasterxml.jackson.databind.JsonNode
import com.google.genai.types.BatchJob
import com.google.genai.types.BatchJobSource
import com.google.genai.types.Content
import com.google.genai.types.GenerateContentConfig
import com.google.genai.types.GenerateContentResponse
import com.google.genai.types.InlinedRequest
import com.google.genai.types.Operation
import com.google.genai.types.UploadFileConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchResult
import org.tekfive.polyglot.BatchState
import org.tekfive.polyglot.BatchStatus
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.UnsupportedCapabilityException
import org.tekfive.polyglot.requireProvider
import org.tekfive.polyglot.validateForBatch
import java.nio.file.Files
import java.util.Optional

private const val BATCH_ITEM_KEY = "key"
private const val JSONL_MIME_TYPE = "application/jsonl"
private const val MODELS_PREFIX = "models/"
private const val BATCHES_PREFIX = "batches/"

internal suspend fun GeminiProvider.submitGeminiBatch(items: List<BatchItem>): BatchHandle {
    items.validateForBatch(this)
    if (vertexAi) {
        throw UnsupportedCapabilityException(
            id,
            Capability.BATCH,
            "Gemini batch API requires Gemini Developer API; Vertex AI batch jobs require GCS or BigQuery storage",
        )
    }

    val models = items.map { it.request.target.model }.distinct()
    val model = models.singleOrNull()
    require(model != null) {
        "Gemini batch items must all target the same model, found: $models"
    }

    val prepared = mutableListOf<PreparedBatchItem>()
    val inlinedRequests = mutableListOf<InlinedRequest>()
    var estimatedInlineBytes = 0L
    for (item in items) {
        val contents = item.request.toContents()
        val config = item.request.toConfig(forBatch = true)
        val inlined = InlinedRequest.builder()
            .contents(contents)
            .config(config)
            .metadata(mapOf(BATCH_ITEM_KEY to item.id))
            .build()
        prepared += PreparedBatchItem(item.id, contents, config)
        inlinedRequests += inlined
        estimatedInlineBytes += inlined.toJson().toByteArray(Charsets.UTF_8).size
    }

    return withContext(Dispatchers.IO) {
        val source = if (estimatedInlineBytes <= batchInlineMaxBytes) {
            BatchJobSource.builder()
                .inlinedRequests(inlinedRequests)
                .build()
        } else {
            val jsonlBytes = buildBatchJsonl(prepared)
            val uploadConfig = UploadFileConfig.builder()
                .mimeType(JSONL_MIME_TYPE)
                .build()
            val uploaded = sdkCall { client.files.upload(jsonlBytes, uploadConfig) }
            val fileName = uploaded.name().orElse(null)?.takeIf { it.isNotBlank() }
            if (fileName == null) {
                throw ProviderException(id, ProviderErrorKind.INVALID_RESPONSE, "Gemini returned no uploaded file name")
            }
            BatchJobSource.builder()
                .fileName(fileName)
                .build()
        }

        val job = sdkCall { client.batches.create(model, source, null) }
        val jobName = job.name().orElse(null)?.takeIf { it.isNotBlank() }
        if (jobName == null) {
            throw ProviderException(id, ProviderErrorKind.INVALID_RESPONSE, "Gemini returned no batch job name")
        }
        BatchHandle(id, jobName)
    }
}

internal suspend fun GeminiProvider.getGeminiBatchStatus(handle: BatchHandle): BatchStatus {
    handle.requireProvider(id)
    validateBatchHandleId(handle)
    return withContext(Dispatchers.IO) {
        fetchBatchJobSnapshot(handle.id).toBatchStatus(handle)
    }
}

internal suspend fun GeminiProvider.getGeminiBatchResults(handle: BatchHandle): List<BatchResult> {
    handle.requireProvider(id)
    validateBatchHandleId(handle)
    return withContext(Dispatchers.IO) {
        val snapshot = fetchBatchJobSnapshot(handle.id)
        val defaultModel = snapshot.model?.removePrefix(MODELS_PREFIX)?.takeIf { it.isNotBlank() }
        val destFileName = snapshot.destFileName
        val inlinedResponses = snapshot.inlinedResponses

        if (destFileName != null) {
            val jsonl = downloadFileText(destFileName)
            parseJsonlBatchResults(jsonl, defaultModel)
        } else if (inlinedResponses != null) {
            parseInlinedBatchResults(inlinedResponses, defaultModel)
        } else if (mapGeminiBatchState(snapshot.rawState) == BatchState.COMPLETED) {
            emptyList()
        } else {
            val jobError = snapshot.jobError
            if (jobError != null) {
                throw jobError.toProviderException(id)
            }
            throw ProviderException(
                id,
                ProviderErrorKind.INVALID_RESPONSE,
                "Gemini batch '${handle.id}' has no results available (state=${snapshot.rawState ?: "UNKNOWN"})",
            )
        }
    }
}

internal suspend fun GeminiProvider.cancelGeminiBatch(handle: BatchHandle): BatchStatus {
    handle.requireProvider(id)
    validateBatchHandleId(handle)
    return withContext(Dispatchers.IO) {
        sdkCall { client.batches.cancel(handle.id, null) }
        fetchBatchJobSnapshot(handle.id).toBatchStatus(handle)
    }
}

internal suspend fun GeminiProvider.deleteGeminiBatch(handle: BatchHandle) {
    handle.requireProvider(id)
    validateBatchHandleId(handle)
    withContext(Dispatchers.IO) {
        val snapshot = ignoreNotFound { fetchBatchJobSnapshot(handle.id) }
        if (snapshot != null && !vertexAi) {
            val filesToDelete = listOfNotNull(snapshot.srcFileName, snapshot.destFileName)
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .distinct()
            for (fileName in filesToDelete) {
                ignoreNotFound { sdkCall { client.files.delete(fileName, null) } }
            }
        }
        ignoreNotFound { sdkCall { client.batches.delete(handle.id, null) } }
    }
}

private fun GeminiProvider.validateBatchHandleId(handle: BatchHandle) {
    if (!vertexAi) {
        require(handle.id.startsWith(BATCHES_PREFIX) && handle.id.length > BATCHES_PREFIX.length) {
            "Invalid Gemini batch handle ID '${handle.id}'; expected format 'batches/<id>'"
        }
    }
}

private fun GeminiProvider.fetchBatchJobSnapshot(batchName: String): GeminiBatchSnapshot {
    if (vertexAi) {
        val job = sdkCall { client.batches.get(batchName, null) }
        return job.toSnapshot()
    }
    val operation = sdkCall { client.operations.get(RawBatchOperation(batchName), null) }
    val raw = operation.rawJson
    if (raw == null || !raw.isObject) {
        throw ProviderException(id, ProviderErrorKind.INVALID_RESPONSE, "Gemini returned an invalid batch job payload")
    }
    return parseRawBatchJobSnapshot(raw)
}

private fun GeminiProvider.downloadFileText(fileName: String): String {
    val tempFile = Files.createTempFile("polyglot-gemini-batch-", ".jsonl")
    return try {
        sdkCall { client.files.download(fileName, tempFile.toAbsolutePath().toString(), null) }
        Files.readString(tempFile, Charsets.UTF_8)
    } finally {
        Files.deleteIfExists(tempFile)
    }
}

private fun GeminiProvider.parseJsonlBatchResults(jsonl: String, defaultModel: String?): List<BatchResult> {
    val results = mutableListOf<BatchResult>()
    for (rawLine in jsonl.lineSequence()) {
        val line = rawLine.trim()
        if (line.isEmpty()) {
            continue
        }
        val element = try {
            GeminiProvider.JSON.parseToJsonElement(line).jsonObject
        } catch (error: RuntimeException) {
            throw ProviderException(
                id,
                ProviderErrorKind.INVALID_RESPONSE,
                "Failed to parse Gemini batch JSONL line",
                cause = error,
            )
        }

        val itemId = element[BATCH_ITEM_KEY]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        if (itemId == null) {
            throw ProviderException(id, ProviderErrorKind.INVALID_RESPONSE, "Gemini batch output line is missing key")
        }

        val errorElement = element["error"]
        if (errorElement != null && errorElement !is JsonNull) {
            val errorObj = errorElement.jsonObject
            val code = errorObj["code"]?.jsonPrimitive?.intOrNull
                ?: errorObj["code"]?.jsonPrimitive?.contentOrNull?.toIntOrNull()
            val status = errorObj["status"]?.jsonPrimitive?.contentOrNull
            val message = errorObj["message"]?.jsonPrimitive?.contentOrNull ?: "Gemini batch item '$itemId' failed"
            results += BatchResult(
                id = itemId,
                error = ProviderException(id, mapGeminiItemErrorKind(code, status), message, statusCode = code),
            )
            continue
        }

        val responseElement = element["response"]
        if (responseElement != null && responseElement !is JsonNull) {
            results += parseResponseBatchResult(itemId, responseElement.toString(), defaultModel)
            continue
        }

        results += BatchResult(
            id = itemId,
            error = ProviderException(
                id,
                ProviderErrorKind.INVALID_RESPONSE,
                "Gemini batch output for '$itemId' contained neither response nor error",
            ),
        )
    }
    return results
}

private fun GeminiProvider.parseInlinedBatchResults(
    items: List<RawInlinedResponse>,
    defaultModel: String?,
): List<BatchResult> {
    val results = mutableListOf<BatchResult>()
    for ((index, item) in items.withIndex()) {
        val itemId = item.key?.takeIf { it.isNotBlank() } ?: index.toString()
        val error = item.error
        if (error != null) {
            results += BatchResult(id = itemId, error = error.toProviderException(id, itemId))
            continue
        }
        val responseJson = item.responseJson
        if (responseJson != null) {
            results += parseResponseBatchResult(itemId, responseJson, defaultModel)
            continue
        }
        results += BatchResult(
            id = itemId,
            error = ProviderException(
                id,
                ProviderErrorKind.INVALID_RESPONSE,
                "Gemini inline batch output for '$itemId' contained neither response nor error",
            ),
        )
    }
    return results
}

private fun GeminiProvider.parseResponseBatchResult(
    itemId: String,
    responseJson: String,
    defaultModel: String?,
): BatchResult {
    val sdkResponse = try {
        GenerateContentResponse.fromJson(responseJson)
    } catch (error: RuntimeException) {
        return BatchResult(
            id = itemId,
            error = ProviderException(
                id,
                ProviderErrorKind.INVALID_RESPONSE,
                "Failed to decode Gemini batch response for '$itemId'",
                cause = error,
            ),
        )
    }
    val modelName = defaultModel
        ?: sdkResponse.modelVersion().orElse(null)?.removePrefix(MODELS_PREFIX)?.takeIf { it.isNotBlank() }
        ?: "unknown"
    val chatResponse = sdkResponse.toPolyglot(
        target = ModelTarget(id, modelName),
        parseStructuredOutput = false,
        autoDetectJsonOutput = true,
    )
    return BatchResult(id = itemId, response = chatResponse)
}

private fun buildBatchJsonl(items: List<PreparedBatchItem>): ByteArray {
    val builder = StringBuilder()
    for ((index, item) in items.withIndex()) {
        if (index > 0) {
            builder.append('\n')
        }
        val line = buildJsonObject {
            put(BATCH_ITEM_KEY, item.id)
            put("request", buildGenerateContentRequestJson(item.contents, item.config))
        }
        builder.append(line.toString())
    }
    return builder.toString().toByteArray(Charsets.UTF_8)
}

private fun buildGenerateContentRequestJson(
    contents: List<Content>,
    config: GenerateContentConfig,
): JsonObject {
    return buildJsonObject {
        put("contents", JsonArray(contents.map { GeminiProvider.JSON.parseToJsonElement(it.toJson()) }))
        config.systemInstruction().orElse(null)?.let {
            put("systemInstruction", GeminiProvider.JSON.parseToJsonElement(it.toJson()))
        }
        config.cachedContent().orElse(null)?.let {
            put("cachedContent", it)
        }
        config.tools().orElse(null)?.takeIf { it.isNotEmpty() }?.let { tools ->
            put("tools", JsonArray(tools.map { GeminiProvider.JSON.parseToJsonElement(it.toJson()) }))
        }
        config.toolConfig().orElse(null)?.let {
            put("toolConfig", GeminiProvider.JSON.parseToJsonElement(it.toJson()))
        }

        val generationConfig = buildJsonObject {
            config.temperature().orElse(null)?.let { put("temperature", it) }
            config.maxOutputTokens().orElse(null)?.let { put("maxOutputTokens", it) }
            config.topP().orElse(null)?.let { put("topP", it) }
            config.topK().orElse(null)?.let { put("topK", it) }
            config.stopSequences().orElse(null)?.takeIf { it.isNotEmpty() }?.let { sequences ->
                put("stopSequences", JsonArray(sequences.map(::JsonPrimitive)))
            }
            config.presencePenalty().orElse(null)?.let { put("presencePenalty", it) }
            config.frequencyPenalty().orElse(null)?.let { put("frequencyPenalty", it) }
            config.responseMimeType().orElse(null)?.let { put("responseMimeType", it) }
            config.responseJsonSchema().orElse(null)?.let { put("responseJsonSchema", it.toJsonElement()) }
            config.thinkingConfig().orElse(null)?.let {
                put("thinkingConfig", GeminiProvider.JSON.parseToJsonElement(it.toJson()))
            }
        }
        if (generationConfig.isNotEmpty()) {
            put("generationConfig", generationConfig)
        }
    }
}

private fun BatchJob.toSnapshot(): GeminiBatchSnapshot {
    val stats = completionStats().orElse(null)
    val counts = buildMap {
        val succeeded = stats?.successfulCount()?.orElse(null)
        val failed = stats?.failedCount()?.orElse(null)
        val pending = stats?.incompleteCount()?.orElse(null)
        if (succeeded != null || failed != null || pending != null) {
            put("requestCount", (succeeded ?: 0L) + (failed ?: 0L) + (pending ?: 0L))
        }
        if (succeeded != null) {
            put("successfulRequestCount", succeeded)
        }
        if (failed != null) {
            put("failedRequestCount", failed)
        }
        if (pending != null) {
            put("pendingRequestCount", pending)
        }
    }
    val destValue = dest().orElse(null)
    val inlined = destValue?.inlinedResponses()?.orElse(null)?.map { response ->
        val err = response.error().orElse(null)
        RawInlinedResponse(
            key = response.metadata().orElse(null)?.get(BATCH_ITEM_KEY),
            responseJson = response.response().orElse(null)?.toJson(),
            error = err?.let {
                RawBatchError(
                    code = it.code().orElse(null),
                    status = null,
                    message = it.message().orElse(null),
                )
            },
        )
    }
    val jobErr = error().orElse(null)
    return GeminiBatchSnapshot(
        rawState = state().orElse(null)?.toString(),
        model = model().orElse(null),
        srcFileName = src().orElse(null)?.fileName()?.orElse(null),
        destFileName = destValue?.fileName()?.orElse(null),
        createTime = createTime().orElse(null)?.toString(),
        endTime = endTime().orElse(null)?.toString(),
        counts = counts,
        inlinedResponses = inlined,
        jobError = jobErr?.let {
            RawBatchError(
                code = it.code().orElse(null),
                status = null,
                message = it.message().orElse(null),
            )
        },
    )
}

private fun parseRawBatchJobSnapshot(raw: JsonNode): GeminiBatchSnapshot {
    val meta = raw["metadata"]?.takeIf { it.isObject }
    val responseNode = raw["response"]?.takeIf { it.isObject }
    val outputNode = meta?.get("output")?.takeIf { it.isObject }
    val destNode = raw["dest"]?.takeIf { it.isObject }

    val rawState = meta?.textOrNull("state") ?: raw.textOrNull("state")
    val model = meta?.textOrNull("model") ?: raw.textOrNull("model")
    val createTime = meta?.textOrNull("createTime") ?: raw.textOrNull("createTime")
    val endTime = meta?.textOrNull("endTime") ?: raw.textOrNull("endTime")
    val srcFileName = meta?.get("inputConfig")?.textOrNull("fileName")
        ?: raw["inputConfig"]?.textOrNull("fileName")
        ?: raw["src"]?.textOrNull("fileName")
    val destFileName = outputNode?.textOrNull("responsesFile")
        ?: responseNode?.textOrNull("responsesFile")
        ?: destNode?.textOrNull("fileName")

    val inlinedArray = outputNode?.get("inlinedResponses")?.get("inlinedResponses")?.takeIf { it.isArray }
        ?: responseNode?.get("inlinedResponses")?.get("inlinedResponses")?.takeIf { it.isArray }
        ?: destNode?.get("inlinedResponses")?.takeIf { it.isArray }
    val inlinedResponses = inlinedArray?.map { item ->
        val key = item["metadata"]?.textOrNull(BATCH_ITEM_KEY) ?: item.textOrNull(BATCH_ITEM_KEY)
        val errorNode = item["error"]?.takeIf { it.isObject }
        val responseBody = item["response"]?.takeIf { it.isObject }
        RawInlinedResponse(
            key = key,
            responseJson = responseBody?.toString(),
            error = errorNode?.toRawBatchError(),
        )
    }

    val counts = parseBatchCounts(meta?.get("batchStats") ?: raw["batchStats"], raw["completionStats"])
    val jobError = raw["error"]?.takeIf { it.isObject }?.toRawBatchError()

    return GeminiBatchSnapshot(
        rawState = rawState,
        model = model,
        srcFileName = srcFileName,
        destFileName = destFileName,
        createTime = createTime,
        endTime = endTime,
        counts = counts,
        inlinedResponses = inlinedResponses,
        jobError = jobError,
    )
}

private fun parseBatchCounts(batchStats: JsonNode?, completionStats: JsonNode?): Map<String, Long> {
    if (batchStats != null && batchStats.isObject) {
        return buildMap {
            batchStats.longOrNull("requestCount")?.let { put("requestCount", it) }
            batchStats.longOrNull("successfulRequestCount")?.let { put("successfulRequestCount", it) }
            batchStats.longOrNull("failedRequestCount")?.let { put("failedRequestCount", it) }
            batchStats.longOrNull("pendingRequestCount")?.let { put("pendingRequestCount", it) }
        }
    }
    if (completionStats != null && completionStats.isObject) {
        return buildMap {
            val succeeded = completionStats.longOrNull("successfulCount")
            val failed = completionStats.longOrNull("failedCount")
            val pending = completionStats.longOrNull("incompleteCount")
            if (succeeded != null || failed != null || pending != null) {
                put("requestCount", (succeeded ?: 0L) + (failed ?: 0L) + (pending ?: 0L))
            }
            if (succeeded != null) {
                put("successfulRequestCount", succeeded)
            }
            if (failed != null) {
                put("failedRequestCount", failed)
            }
            if (pending != null) {
                put("pendingRequestCount", pending)
            }
        }
    }
    return emptyMap()
}

private fun GeminiBatchSnapshot.toBatchStatus(handle: BatchHandle): BatchStatus {
    val metadata = buildMap {
        rawState?.takeIf { it.isNotBlank() }?.let { put("providerState", it) }
        model?.takeIf { it.isNotBlank() }?.let { put("model", it) }
        srcFileName?.takeIf { it.isNotBlank() }?.let { put("srcFileName", it) }
        destFileName?.takeIf { it.isNotBlank() }?.let { put("destFileName", it) }
        createTime?.takeIf { it.isNotBlank() }?.let { put("createTime", it) }
        endTime?.takeIf { it.isNotBlank() }?.let { put("endTime", it) }
    }
    return BatchStatus(
        handle = handle,
        state = mapGeminiBatchState(rawState),
        counts = counts,
        metadata = metadata,
    )
}

private fun mapGeminiBatchState(rawState: String?): BatchState {
    return when (rawState?.uppercase()) {
        "JOB_STATE_QUEUED", "JOB_STATE_PENDING", "BATCH_STATE_QUEUED", "BATCH_STATE_PENDING" -> BatchState.QUEUED
        "JOB_STATE_RUNNING", "JOB_STATE_UPDATING", "JOB_STATE_PAUSED",
        "BATCH_STATE_RUNNING", "BATCH_STATE_UPDATING", -> BatchState.RUNNING
        "JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED",
        "BATCH_STATE_SUCCEEDED", "BATCH_STATE_PARTIALLY_SUCCEEDED", -> BatchState.COMPLETED
        "JOB_STATE_FAILED", "BATCH_STATE_FAILED" -> BatchState.FAILED
        "JOB_STATE_CANCELLING", "JOB_STATE_CANCELLED",
        "BATCH_STATE_CANCELLING", "BATCH_STATE_CANCELLED", -> BatchState.CANCELLED
        "JOB_STATE_EXPIRED", "BATCH_STATE_EXPIRED" -> BatchState.EXPIRED
        else -> BatchState.QUEUED
    }
}

private fun mapGeminiItemErrorKind(code: Int?, status: String?): ProviderErrorKind {
    val byStatus = when (status?.uppercase()) {
        "INVALID_ARGUMENT", "FAILED_PRECONDITION", "OUT_OF_RANGE" -> ProviderErrorKind.INVALID_REQUEST
        "UNAUTHENTICATED" -> ProviderErrorKind.AUTHENTICATION
        "PERMISSION_DENIED" -> ProviderErrorKind.PERMISSION
        "NOT_FOUND" -> ProviderErrorKind.NOT_FOUND
        "RESOURCE_EXHAUSTED" -> ProviderErrorKind.RATE_LIMIT
        "DEADLINE_EXCEEDED" -> ProviderErrorKind.TIMEOUT
        "UNAVAILABLE", "INTERNAL", "ABORTED", "DATA_LOSS" -> ProviderErrorKind.PROVIDER_UNAVAILABLE
        else -> null
    }
    if (byStatus != null) {
        return byStatus
    }
    return when (code) {
        400, 422, 3, 9, 11 -> ProviderErrorKind.INVALID_REQUEST
        401, 16 -> ProviderErrorKind.AUTHENTICATION
        403, 7 -> ProviderErrorKind.PERMISSION
        404, 5 -> ProviderErrorKind.NOT_FOUND
        408, 504, 4 -> ProviderErrorKind.TIMEOUT
        429, 8 -> ProviderErrorKind.RATE_LIMIT
        in 500..599, 10, 13, 14, 15 -> ProviderErrorKind.PROVIDER_UNAVAILABLE
        else -> ProviderErrorKind.UNKNOWN
    }
}

private inline fun <T> ignoreNotFound(block: () -> T): T? {
    return try {
        block()
    } catch (error: ProviderException) {
        if (error.kind == ProviderErrorKind.NOT_FOUND) {
            null
        } else {
            throw error
        }
    }
}

private fun JsonNode.textOrNull(field: String): String? {
    val node = get(field)
    if (node == null || node.isNull) {
        return null
    }
    return node.asText().takeIf { it.isNotBlank() }
}

private fun JsonNode.longOrNull(field: String): Long? {
    val node = get(field)
    if (node == null || node.isNull) {
        return null
    }
    return node.asText().toLongOrNull()
}

private fun JsonNode.toRawBatchError(): RawBatchError {
    val codeNode = get("code")
    val code = if (codeNode != null && !codeNode.isNull) {
        codeNode.asText().toIntOrNull()
    } else {
        null
    }
    return RawBatchError(
        code = code,
        status = textOrNull("status"),
        message = textOrNull("message"),
    )
}

private class PreparedBatchItem(
    val id: String,
    val contents: List<Content>,
    val config: GenerateContentConfig,
)

private class RawBatchError(
    val code: Int?,
    val status: String?,
    val message: String?,
) {
    fun toProviderException(providerId: org.tekfive.polyglot.ProviderId, itemId: String? = null): ProviderException {
        val defaultMessage = if (itemId != null) {
            "Gemini batch item '$itemId' failed"
        } else {
            "Gemini batch job failed"
        }
        return ProviderException(
            provider = providerId,
            kind = mapGeminiItemErrorKind(code, status),
            message = message ?: defaultMessage,
            statusCode = code,
        )
    }
}

private class RawInlinedResponse(
    val key: String?,
    val responseJson: String?,
    val error: RawBatchError?,
)

private class GeminiBatchSnapshot(
    val rawState: String?,
    val model: String?,
    val srcFileName: String?,
    val destFileName: String?,
    val createTime: String?,
    val endTime: String?,
    val counts: Map<String, Long>,
    val inlinedResponses: List<RawInlinedResponse>?,
    val jobError: RawBatchError?,
)

private class RawBatchOperation(
    private val operationName: String,
    val rawJson: JsonNode? = null,
) : Operation<JsonNode, RawBatchOperation>() {
    override fun name(): Optional<String> {
        return Optional.of(operationName)
    }

    override fun metadata(): Optional<Map<String, Any>> {
        return Optional.empty()
    }

    override fun done(): Optional<Boolean> {
        return Optional.empty()
    }

    override fun error(): Optional<Map<String, Any>> {
        return Optional.empty()
    }

    override fun response(): Optional<JsonNode> {
        return Optional.ofNullable(rawJson)
    }

    override fun fromApiResponse(response: JsonNode, isVertexAi: Boolean): RawBatchOperation {
        return RawBatchOperation(operationName, response)
    }
}
