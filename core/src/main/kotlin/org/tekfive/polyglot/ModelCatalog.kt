package org.tekfive.polyglot

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import java.math.BigDecimal

/**
 * Optional provider capability for listing available models and provider-reported metadata.
 */
interface ModelCatalogProvider : ModelProvider {
    suspend fun listModels(): List<ProviderModelInfo>
}

/**
 * Model architecture metadata reported by a provider (for example OpenRouter's `architecture` block).
 */
data class ModelArchitecture(
    val modality: String? = null,
    val inputModalities: Set<String> = emptySet(),
    val outputModalities: Set<String> = emptySet(),
    val tokenizer: String? = null,
    val instructType: String? = null,
)

/**
 * Provider-reported model pricing in USD.
 *
 * Token-priced fields ([prompt], [completion], [internalReasoning], [inputCacheRead], [inputCacheWrite])
 * are expressed in **USD per single token** (for example `0.000003` equals `$3.00 / 1M tokens`),
 * preserving OpenRouter's native decimal precision. [image] is USD per image, [request] is USD per
 * request, and [webSearch] is USD per web search operation.
 */
data class ModelPricing(
    val prompt: BigDecimal? = null,
    val completion: BigDecimal? = null,
    val image: BigDecimal? = null,
    val request: BigDecimal? = null,
    val webSearch: BigDecimal? = null,
    val internalReasoning: BigDecimal? = null,
    val inputCacheRead: BigDecimal? = null,
    val inputCacheWrite: BigDecimal? = null,
) {
    val promptPerMillion: BigDecimal?
        get() = prompt?.multiply(ONE_MILLION)

    val completionPerMillion: BigDecimal?
        get() = completion?.multiply(ONE_MILLION)

    val internalReasoningPerMillion: BigDecimal?
        get() = internalReasoning?.multiply(ONE_MILLION)

    val inputCacheReadPerMillion: BigDecimal?
        get() = inputCacheRead?.multiply(ONE_MILLION)

    val inputCacheWritePerMillion: BigDecimal?
        get() = inputCacheWrite?.multiply(ONE_MILLION)

    companion object {
        private val ONE_MILLION = BigDecimal(1_000_000)
    }
}

/**
 * Primary upstream host limits reported by routing providers such as OpenRouter (`top_provider`).
 */
data class ModelTopProvider(
    val contextLength: Int? = null,
    val maxCompletionTokens: Int? = null,
    val isModerated: Boolean? = null,
)

/**
 * Provider-neutral model catalog entry.
 *
 * Fields unsupported by a provider are `null` or empty. Capability booleans ([supportsVision],
 * [supportsTools], [supportsStructuredOutput], [supportsReasoning], [supportsDocuments],
 * [supportsAudio]) record explicit provider declarations when available; callers may also inspect
 * [effectiveSupportsVision] etc. to fall back to deriving from [architecture] and [supportedParameters].
 */
data class ProviderModelInfo(
    val id: String,
    val canonicalSlug: String? = null,
    val name: String? = null,
    val description: String? = null,
    val createdAt: Long? = null,
    val expirationDate: String? = null,
    val contextLength: Int? = null,
    val maxOutputTokens: Int? = null,
    val architecture: ModelArchitecture? = null,
    val pricing: ModelPricing? = null,
    val topProvider: ModelTopProvider? = null,
    val supportedParameters: Set<String> = emptySet(),
    val defaultParameters: Map<String, JsonElement> = emptyMap(),
    val perRequestLimits: Map<String, JsonElement> = emptyMap(),
    val huggingFaceId: String? = null,
    val ownedBy: String? = null,
    val supportsVision: Boolean? = null,
    val supportsTools: Boolean? = null,
    val supportsStructuredOutput: Boolean? = null,
    val supportsReasoning: Boolean? = null,
    val supportsDocuments: Boolean? = null,
    val supportsAudio: Boolean? = null,
    val rawMetadata: JsonObject? = null,
) {
    init {
        require(id.isNotBlank()) { "Model ID must not be blank" }
    }

    val effectiveSupportsVision: Boolean?
        get() = supportsVision ?: architecture?.inputModalities?.takeIf { it.isNotEmpty() }?.let { "image" in it }

    val effectiveSupportsTools: Boolean?
        get() = supportsTools ?: supportedParameters.takeIf { it.isNotEmpty() }?.let { "tools" in it }

    val effectiveSupportsStructuredOutput: Boolean?
        get() = supportsStructuredOutput ?: supportedParameters.takeIf { it.isNotEmpty() }?.let { "structured_outputs" in it }

    val effectiveSupportsReasoning: Boolean?
        get() = supportsReasoning ?: supportedParameters.takeIf { it.isNotEmpty() }?.let {
            "reasoning" in it || "include_reasoning" in it
        }

    val effectiveSupportsDocuments: Boolean?
        get() = supportsDocuments ?: architecture?.inputModalities?.takeIf { it.isNotEmpty() }?.let { "file" in it }

    val effectiveSupportsAudio: Boolean?
        get() = supportsAudio ?: architecture?.inputModalities?.takeIf { it.isNotEmpty() }?.let { "audio" in it }
}
