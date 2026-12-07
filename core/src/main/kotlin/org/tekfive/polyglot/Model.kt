package org.tekfive.polyglot

import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

@JvmInline
value class ProviderId(val value: String) {
    init {
        require(value.isNotBlank()) { "Provider ID must not be blank" }
    }

    override fun toString(): String = value
}

data class ModelTarget(
    val provider: ProviderId,
    val model: String,
) {
    init {
        require(model.isNotBlank()) { "Model must not be blank" }
    }
}

enum class Capability {
    CHAT,
    STREAMING,
    STREAMING_TOOL_CALLS,
    STRUCTURED_OUTPUT,
    /** Answers that are well-formed JSON without a schema: [ResponseFormat.Json]. */
    JSON_OUTPUT,
    TOOLS,
    REASONING,
    IMAGE_INPUT,
    DOCUMENT_INPUT,
    AUDIO_INPUT,
    EMBEDDINGS,
    BATCH,
    PROMPT_CACHING,
    CACHE_KEY,
    CACHE_TTL,
    CACHE_BREAKPOINTS,
    CACHED_CONTENT,
    /** The adapter can explicitly request standard serving; model availability is provider-defined. */
    INFERENCE_SPEED_STANDARD,
    /** The adapter can request premium fast serving; model availability is provider-defined. */
    INFERENCE_SPEED_FAST,
    /** The adapter can request ultrafast serving; model availability is provider-defined. */
    INFERENCE_SPEED_ULTRAFAST,
    WEB_SEARCH,
    /** Lists available models and provider-reported metadata via [ModelCatalogProvider]. */
    MODEL_CATALOG,
}

enum class MessageRole {
    SYSTEM,
    USER,
    ASSISTANT,
    TOOL,
}

sealed interface ContentPart {
    data class Text(val text: String) : ContentPart
    data class Image(val source: ContentSource) : ContentPart
    data class Document(val source: ContentSource) : ContentPart
    data class Audio(val source: ContentSource) : ContentPart
    @OptIn(ExperimentalVersionOverloading::class)
    data class ToolCall(
        val id: String,
        val name: String,
        val arguments: JsonObject,
        @IntroducedAt("1.3.1") val thoughtSignature: String? = null,
    ) : ContentPart

    data class ToolResult(
        val callId: String,
        val name: String,
        val result: JsonElement,
        val isError: Boolean = false,
    ) : ContentPart

    /**
     * Opaque provider-specific content preserved for multi-turn replay within [provider], such as
     * server-side tool invocations and their responses. Other providers ignore it.
     */
    data class ProviderData(
        val provider: ProviderId,
        val type: String,
        val data: JsonElement,
    ) : ContentPart {
        init {
            require(type.isNotBlank()) { "Provider data type must not be blank" }
        }
    }
}

sealed interface ContentSource {
    val mediaType: String

    data class Url(
        val url: String,
        override val mediaType: String,
    ) : ContentSource

    data class Base64(
        val data: String,
        override val mediaType: String,
    ) : ContentSource
}

data class Message(
    val role: MessageRole,
    val content: List<ContentPart>,
) {
    init {
        require(content.isNotEmpty()) { "Message content must not be empty" }
    }

    val text: String
        get() = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }

    companion object {
        fun system(text: String) = Message(MessageRole.SYSTEM, listOf(ContentPart.Text(text)))
        fun user(text: String) = Message(MessageRole.USER, listOf(ContentPart.Text(text)))
        fun assistant(text: String) = Message(MessageRole.ASSISTANT, listOf(ContentPart.Text(text)))
    }
}

data class ToolDefinition(
    val name: String,
    val description: String,
    val inputSchema: JsonObject,
) {
    init {
        require(name.matches(Regex("[A-Za-z0-9_-]+"))) {
            "Tool names may contain only letters, digits, underscores, and hyphens"
        }
    }
}

sealed interface ToolChoice {
    data object Auto : ToolChoice
    data object None : ToolChoice
    data object Required : ToolChoice
    data class Named(val name: String) : ToolChoice
}

sealed interface ResponseFormat {
    data object Text : ResponseFormat

    /**
     * One JSON value with no schema, through the provider's JSON mode, which keeps the answer well-formed JSON. Use it
     * when a schema is too large or too loose for a provider's structured output; describe the shape in the prompt.
     * OpenAI requires the word "JSON" somewhere in the messages.
     */
    data object Json : ResponseFormat

    data class JsonSchema(
        val name: String,
        val schema: JsonObject,
        val description: String? = null,
        val strict: Boolean = true,
    ) : ResponseFormat
}

enum class ReasoningEffort {
    NONE,
    LOW,
    MEDIUM,
    HIGH,
    /** Extra-high effort for models that accept `xhigh`. */
    XHIGH,
}

data class GenerationOptions(
    val temperature: Double? = null,
    val maxOutputTokens: Int? = null,
    val topP: Double? = null,
    val topK: Int? = null,
    val stopSequences: List<String> = emptyList(),
    val presencePenalty: Double? = null,
    val frequencyPenalty: Double? = null,
    val reasoningEffort: ReasoningEffort? = null,
    /** Null preserves provider defaults. Faster serving can incur premium charges. */
    val inferenceSpeed: InferenceSpeed? = null,
) {
    init {
        maxOutputTokens?.let { require(it > 0) { "maxOutputTokens must be positive" } }
        topP?.let { require(it in 0.0..1.0) { "topP must be between 0 and 1" } }
        topK?.let { require(it > 0) { "topK must be positive" } }
    }
}

@OptIn(ExperimentalVersionOverloading::class)
data class ChatRequest(
    val target: ModelTarget,
    val messages: List<Message>,
    val fallbackTargets: List<ModelTarget> = emptyList(),
    val options: GenerationOptions = GenerationOptions(),
    val tools: List<ToolDefinition> = emptyList(),
    val toolChoice: ToolChoice? = null,
    val responseFormat: ResponseFormat = ResponseFormat.Text,
    val providerOptions: JsonObject = JsonObject(emptyMap()),
    val caching: PromptCaching? = null,
    @IntroducedAt("1.3.0") val webSearch: WebSearchOptions? = null,
) {
    init {
        require(messages.isNotEmpty()) { "Messages must not be empty" }
        caching?.cachedContent?.let {
            require(it.target == target) { "Cached content belongs to a different target" }
            require(fallbackTargets.isEmpty()) { "Stored content requests cannot use fallback targets" }
        }
        require(tools.map { it.name }.toSet().size == tools.size) { "Tool names must be unique" }
        if (toolChoice is ToolChoice.Named) {
            require(tools.any { it.name == toolChoice.name }) { "Named tool choice must refer to a declared tool" }
        }
    }

    internal fun forTarget(target: ModelTarget) = copy(target = target, fallbackTargets = emptyList())
}

data class Usage(
    /** Total input, including cache reads and writes. Cache counters are subsets of this value. */
    val inputTokens: Long? = null,
    val outputTokens: Long? = null,
    val reasoningTokens: Long? = null,
    val cacheReadInputTokens: Long? = null,
    val cacheWriteInputTokens: Long? = null,
) {
    val totalTokens: Long?
        get() = if (inputTokens != null && outputTokens != null) inputTokens + outputTokens else null
}

data class RateLimits(
    val requestLimit: Long? = null,
    val tokenLimit: Long? = null,
    val remainingRequests: Long? = null,
    val remainingTokens: Long? = null,
    val resetRequests: String? = null,
    val resetTokens: String? = null,
)

enum class FinishReason {
    STOP,
    MAX_TOKENS,
    TOOL_CALLS,
    CONTENT_FILTER,
    ERROR,
    UNKNOWN,
}

@OptIn(ExperimentalVersionOverloading::class)
data class ChatResponse(
    val target: ModelTarget,
    val content: List<ContentPart>,
    val usage: Usage = Usage(),
    val finishReason: FinishReason = FinishReason.UNKNOWN,
    val structuredOutput: JsonElement? = null,
    val providerMetadata: Map<String, String> = emptyMap(),
    val reasoning: String? = null,
    val rateLimits: RateLimits? = null,
    @IntroducedAt("1.3.0") val webSources: List<WebSource> = emptyList(),
) {
    val text: String
        get() = content.filterIsInstance<ContentPart.Text>().joinToString("") { it.text }

    val toolCalls: List<ContentPart.ToolCall>
        get() = content.filterIsInstance<ContentPart.ToolCall>()
}

sealed interface StreamEvent {
    data class TextDelta(val text: String) : StreamEvent
    data class ReasoningDelta(val text: String) : StreamEvent
    data class ToolCallDelta(
        val index: Int,
        val id: String? = null,
        val name: String? = null,
        val argumentsDelta: String? = null,
    ) : StreamEvent

    data class Completed(val response: ChatResponse) : StreamEvent
}
