package org.tekfive.polyglot

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement

class PolyglotClient(
    providers: Iterable<ModelProvider>,
    private val fallbackPolicy: FallbackPolicy = FallbackPolicy.RetryableOnly,
) {
    private val providerList = providers.toList()
    private val providerById = providerList.associateBy { it.id }

    init {
        require(providerList.map { it.id }.toSet().size == providerList.size) { "Provider IDs must be unique" }
    }

    suspend fun complete(request: ChatRequest): ChatResponse {
        val targets = listOf(request.target) + request.fallbackTargets
        var lastFailure: ProviderException? = null

        targets.forEachIndexed { index, target ->
            val provider = chatProvider(target.provider)
            requireCapabilities(provider, request)
            try {
                return provider.complete(request.forTarget(target))
            } catch (error: ProviderException) {
                lastFailure = error
                val next = targets.getOrNull(index + 1) ?: throw error
                if (!fallbackPolicy.shouldFallback(error, next)) throw error
            }
        }

        throw lastFailure ?: PolyglotException("No chat target was available")
    }

    suspend fun completeJson(request: ChatRequest): JsonElement {
        require(request.responseFormat != ResponseFormat.Text) {
            "completeJson requires ResponseFormat.Json or ResponseFormat.JsonSchema"
        }
        val response = complete(request)
        return response.structuredOutput ?: runCatching { Json.parseToJsonElement(response.text) }
            .getOrElse { throw PolyglotException("Provider returned invalid structured output", it) }
    }

    fun stream(request: ChatRequest): Flow<StreamEvent> = flow {
        val targets = listOf(request.target) + request.fallbackTargets
        var lastFailure: ProviderException? = null

        for ((index, target) in targets.withIndex()) {
            val provider = chatProvider(target.provider)
            requireCapabilities(provider, request, streaming = true)
            var emittedContent = false
            try {
                provider.stream(request.forTarget(target)).collect { event ->
                    if (event !is StreamEvent.Completed) emittedContent = true
                    emit(event)
                }
                return@flow
            } catch (error: ProviderException) {
                lastFailure = error
                val next = targets.getOrNull(index + 1) ?: throw error
                if (emittedContent || !fallbackPolicy.shouldFallback(error, next)) throw error
            }
        }

        throw lastFailure ?: PolyglotException("No streaming target was available")
    }

    suspend fun embed(request: EmbeddingRequest): EmbeddingResponse {
        val targets = listOf(request.target) + request.fallbackTargets
        var lastFailure: ProviderException? = null

        targets.forEachIndexed { index, target ->
            val provider = provider(target.provider) as? EmbeddingProvider
                ?: throw UnsupportedCapabilityException(target.provider, Capability.EMBEDDINGS)
            try {
                return provider.embed(request.forTarget(target))
            } catch (error: ProviderException) {
                lastFailure = error
                val next = targets.getOrNull(index + 1) ?: throw error
                if (!fallbackPolicy.shouldFallback(error, next)) throw error
            }
        }

        throw lastFailure ?: PolyglotException("No embedding target was available")
    }

    fun provider(id: ProviderId): ModelProvider = providerById[id] ?: throw ProviderNotRegisteredException(id)

    suspend fun listModels(providerId: ProviderId): List<ProviderModelInfo> {
        val provider = provider(providerId) as? ModelCatalogProvider
            ?: throw UnsupportedCapabilityException(providerId, Capability.MODEL_CATALOG)
        if (Capability.MODEL_CATALOG !in provider.capabilities) {
            throw UnsupportedCapabilityException(providerId, Capability.MODEL_CATALOG)
        }
        return provider.listModels()
    }

    suspend fun createCachedContent(request: CreateCachedContentRequest): CachedContentHandle =
        cacheProvider(request.target.provider).createCachedContent(request)

    suspend fun getCachedContent(handle: CachedContentHandle): CachedContentHandle =
        cacheProvider(handle.target.provider).getCachedContent(handle)

    suspend fun updateCachedContent(handle: CachedContentHandle, ttl: java.time.Duration): CachedContentHandle =
        cacheProvider(handle.target.provider).updateCachedContent(handle, ttl)

    suspend fun deleteCachedContent(handle: CachedContentHandle) =
        cacheProvider(handle.target.provider).deleteCachedContent(handle)

    suspend fun submitBatch(items: List<BatchItem>): BatchHandle {
        require(items.isNotEmpty()) { "Batch items must not be empty" }
        val targetProviders = items.map { it.request.target.provider }.distinct()
        require(targetProviders.size == 1) {
            "All batch items must target a single provider, found: $targetProviders"
        }
        val provider = batchProvider(targetProviders.single())
        items.validateForBatch(provider)
        return provider.submit(items)
    }

    suspend fun batchStatus(handle: BatchHandle): BatchStatus =
        batchProvider(handle.provider).status(handle)

    suspend fun batchResults(handle: BatchHandle): List<BatchResult> =
        batchProvider(handle.provider).results(handle)

    suspend fun cancelBatch(handle: BatchHandle): BatchStatus =
        batchProvider(handle.provider).cancel(handle)

    suspend fun deleteBatch(handle: BatchHandle) =
        batchProvider(handle.provider).delete(handle)

    private fun batchProvider(id: ProviderId): BatchProvider {
        val provider = provider(id) as? BatchProvider
            ?: throw UnsupportedCapabilityException(id, Capability.BATCH)
        if (Capability.BATCH !in provider.capabilities) {
            throw UnsupportedCapabilityException(id, Capability.BATCH)
        }
        return provider
    }

    private fun cacheProvider(id: ProviderId): CachedContentProvider = provider(id) as? CachedContentProvider
        ?: throw UnsupportedCapabilityException(id, Capability.CACHED_CONTENT)

    private fun chatProvider(id: ProviderId): ChatProvider = provider(id) as? ChatProvider
        ?: throw UnsupportedCapabilityException(id, Capability.CHAT)

    private fun requireCapabilities(provider: ChatProvider, request: ChatRequest, streaming: Boolean = false) {
        request.validateChatCapabilities(provider, streaming)
    }
}
