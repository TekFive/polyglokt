package org.tekfive.polyglot.grok

import kotlinx.coroutines.flow.Flow
import org.tekfive.polyglot.AccessTokenProvider
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatProvider
import org.tekfive.polyglot.validateWebSearch
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ChatResponse
import org.tekfive.polyglot.ModelCatalogProvider
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ProviderModelInfo
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.openaicompatible.OpenAiCompatibleProvider

class GrokConfig(
    internal val tokenProvider: AccessTokenProvider,
    internal val baseUrl: String = GrokProvider.BASE_URL,
    internal val conversationId: String? = null,
    internal val extraHeaders: Map<String, String> = emptyMap(),
) {
    constructor(
        apiKey: String,
        baseUrl: String = GrokProvider.BASE_URL,
        conversationId: String? = null,
        extraHeaders: Map<String, String> = emptyMap(),
    ) : this(AccessTokenProvider { apiKey }, baseUrl, conversationId, extraHeaders) {
        require(apiKey.isNotBlank()) { "apiKey must not be blank" }
    }

    init {
        require(baseUrl.isNotBlank()) { "baseUrl must not be blank" }
        conversationId?.let { require(it.isNotBlank()) { "conversationId must not be blank" } }
    }

    override fun toString() =
        "GrokConfig(credentials=<redacted>, baseUrl=$baseUrl, conversationId=$conversationId, extraHeaderNames=${extraHeaders.keys})"
}

/**
 * Grok chat adapter using xAI's OpenAI-compatible Chat Completions API.
 *
 * xAI-specific features not represented by the portable API can be supplied through
 * [ChatRequest.providerOptions].
 */
class GrokProvider(
    config: GrokConfig,
) : ChatProvider, ModelCatalogProvider, AutoCloseable {
    private val delegate = OpenAiCompatibleProvider(
        id = ID,
        tokenProvider = config.tokenProvider,
        baseUrl = config.baseUrl,
        extraHeaders = buildMap {
            putAll(config.extraHeaders)
            config.conversationId?.let { put(CONVERSATION_ID_HEADER, it) }
        },
        capabilities = CAPABILITIES,
        cacheKeyHeader = CONVERSATION_ID_HEADER,
    )

    override val id = ID
    override val capabilities = CAPABILITIES

    override suspend fun complete(request: ChatRequest): ChatResponse {
        request.validateWebSearch(this)
        return delegate.complete(request)
    }

    override fun stream(request: ChatRequest): Flow<StreamEvent> {
        request.validateWebSearch(this)
        return delegate.stream(request)
    }

    override suspend fun listModels(): List<ProviderModelInfo> = delegate.listModels()

    override fun close() = delegate.close()

    companion object {
        val ID = ProviderId("grok")
        const val BASE_URL = "https://api.x.ai/v1"
        const val CONVERSATION_ID_HEADER = "x-grok-conv-id"

        val CAPABILITIES = setOf(
            Capability.INFERENCE_SPEED_STANDARD,
            Capability.INFERENCE_SPEED_FAST,
            Capability.PROMPT_CACHING,
            Capability.CACHE_KEY,
            Capability.CHAT,
            Capability.WEB_SEARCH,
            Capability.STREAMING,
            Capability.STREAMING_TOOL_CALLS,
            Capability.STRUCTURED_OUTPUT,
            Capability.JSON_OUTPUT,
            Capability.TOOLS,
            Capability.REASONING,
            Capability.IMAGE_INPUT,
            Capability.MODEL_CATALOG,
        )
    }
}
