package org.tekfive.polyglot.openrouter

import okhttp3.OkHttpClient
import org.tekfive.polyglot.AccessTokenProvider
import java.math.BigDecimal

/**
 * Controls whether OpenRouter may route requests to upstream providers that collect prompts/completions.
 */
enum class OpenRouterDataCollection(val wireValue: String) {
    ALLOW("allow"),
    DENY("deny"),
}

/**
 * Ordering preference for OpenRouter provider selection (`provider.sort`).
 */
enum class OpenRouterProviderSort(val wireValue: String) {
    PRICE("price"),
    THROUGHPUT("throughput"),
    LATENCY("latency"),
}

/**
 * PDF parsing engine used by OpenRouter's `file-parser` plugin.
 */
enum class OpenRouterPdfEngine(val wireValue: String) {
    NATIVE("native"),
    MISTRAL_OCR("mistral-ocr"),
    PDF_TEXT("pdf-text"),
    CLOUDFLARE_AI("cloudflare-ai"),
}

/**
 * Default web search configuration for OpenRouter's `web` plugin and `web_search_options`.
 */
data class OpenRouterWebSearchEngine(
    val engine: String? = null,
    val maxResults: Int? = null,
    val searchContextSize: String? = null,
    val searchPrompt: String? = null,
) {
    init {
        engine?.let { require(it.isNotBlank()) { "engine must not be blank" } }
        maxResults?.let { require(it > 0) { "maxResults must be positive" } }
        searchContextSize?.let { require(it.isNotBlank()) { "searchContextSize must not be blank" } }
        searchPrompt?.let { require(it.isNotBlank()) { "searchPrompt must not be blank" } }
    }

    companion object {
        const val ENGINE_NATIVE = "native"
        const val ENGINE_EXA = "exa"
        const val ENGINE_FIRECRAWL = "firecrawl"
        const val ENGINE_PARALLEL = "parallel"
        const val CONTEXT_LOW = "low"
        const val CONTEXT_MEDIUM = "medium"
        const val CONTEXT_HIGH = "high"
    }
}

/**
 * Maximum acceptable upstream pricing caps for OpenRouter routing (`provider.max_price`).
 *
 * Units match OpenRouter's API: [prompt] and [completion] in USD per million tokens;
 * [image] in USD per image; [request] in USD per request.
 */
data class OpenRouterMaxPrice(
    val prompt: BigDecimal? = null,
    val completion: BigDecimal? = null,
    val image: BigDecimal? = null,
    val request: BigDecimal? = null,
) {
    init {
        prompt?.let { require(it >= BigDecimal.ZERO) { "prompt maxPrice must not be negative" } }
        completion?.let { require(it >= BigDecimal.ZERO) { "completion maxPrice must not be negative" } }
        image?.let { require(it >= BigDecimal.ZERO) { "image maxPrice must not be negative" } }
        request?.let { require(it >= BigDecimal.ZERO) { "request maxPrice must not be negative" } }
    }

    fun isEmpty(): Boolean = prompt == null && completion == null && image == null && request == null

    companion object {
        fun fromDoubles(
            prompt: Double? = null,
            completion: Double? = null,
            image: Double? = null,
            request: Double? = null,
        ): OpenRouterMaxPrice = OpenRouterMaxPrice(
            prompt = prompt?.let(BigDecimal::valueOf),
            completion = completion?.let(BigDecimal::valueOf),
            image = image?.let(BigDecimal::valueOf),
            request = request?.let(BigDecimal::valueOf),
        )
    }
}

/**
 * OpenRouter upstream provider routing policy (`provider` object on chat completion requests).
 */
data class OpenRouterRouting(
    val dataCollection: OpenRouterDataCollection? = null,
    val zdr: Boolean? = null,
    val only: List<String> = emptyList(),
    val ignore: List<String> = emptyList(),
    val order: List<String> = emptyList(),
    val allowFallbacks: Boolean? = null,
    val requireParameters: Boolean? = null,
    val sort: OpenRouterProviderSort? = null,
    val quantizations: List<String> = emptyList(),
    val maxPrice: OpenRouterMaxPrice? = null,
    val enforceDistillableText: Boolean? = null,
) {
    init {
        require(only.none { it.isBlank() }) { "routing.only must not contain blank provider names" }
        require(ignore.none { it.isBlank() }) { "routing.ignore must not contain blank provider names" }
        require(order.none { it.isBlank() }) { "routing.order must not contain blank provider names" }
        require(quantizations.none { it.isBlank() }) { "routing.quantizations must not contain blank values" }
    }
}

/**
 * Configuration for [OpenRouterProvider].
 */
class OpenRouterConfig(
    internal val tokenProvider: AccessTokenProvider,
    internal val baseUrl: String = OpenRouterProvider.BASE_URL,
    internal val appUrl: String? = null,
    internal val appName: String? = null,
    internal val routing: OpenRouterRouting? = null,
    internal val pdfEngine: OpenRouterPdfEngine? = null,
    internal val webSearchEngine: OpenRouterWebSearchEngine? = null,
    internal val transforms: List<String> = emptyList(),
    internal val models: List<String> = emptyList(),
    internal val route: String? = null,
    internal val user: String? = null,
    internal val httpClient: OkHttpClient? = null,
    internal val extraHeaders: Map<String, String> = emptyMap(),
) {
    constructor(
        apiKey: String,
        baseUrl: String = OpenRouterProvider.BASE_URL,
        appUrl: String? = null,
        appName: String? = null,
        routing: OpenRouterRouting? = null,
        pdfEngine: OpenRouterPdfEngine? = null,
        webSearchEngine: OpenRouterWebSearchEngine? = null,
        transforms: List<String> = emptyList(),
        models: List<String> = emptyList(),
        route: String? = null,
        user: String? = null,
        httpClient: OkHttpClient? = null,
        extraHeaders: Map<String, String> = emptyMap(),
    ) : this(
        tokenProvider = AccessTokenProvider { apiKey },
        baseUrl = baseUrl,
        appUrl = appUrl,
        appName = appName,
        routing = routing,
        pdfEngine = pdfEngine,
        webSearchEngine = webSearchEngine,
        transforms = transforms,
        models = models,
        route = route,
        user = user,
        httpClient = httpClient,
        extraHeaders = extraHeaders,
    ) {
        require(apiKey.isNotBlank()) { "apiKey must not be blank" }
    }

    init {
        require(baseUrl.isNotBlank()) { "baseUrl must not be blank" }
        appUrl?.let { require(it.isNotBlank()) { "appUrl must not be blank" } }
        appName?.let { require(it.isNotBlank()) { "appName must not be blank" } }
        route?.let { require(it.isNotBlank()) { "route must not be blank" } }
        user?.let { require(it.isNotBlank()) { "user must not be blank" } }
        require(transforms.none { it.isBlank() }) { "transforms must not contain blank values" }
        require(models.none { it.isBlank() }) { "models must not contain blank values" }
    }

    override fun toString() =
        "OpenRouterConfig(credentials=<redacted>, baseUrl=$baseUrl, appUrl=$appUrl, appName=$appName, " +
            "routing=$routing, pdfEngine=$pdfEngine, webSearchEngine=$webSearchEngine, " +
            "transforms=$transforms, models=$models, route=$route, user=$user, extraHeaderNames=${extraHeaders.keys})"
}
