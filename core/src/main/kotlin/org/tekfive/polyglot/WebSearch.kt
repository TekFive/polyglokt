package org.tekfive.polyglot

/** Enables provider-hosted web search for this request. */
data class WebSearchOptions(
    val maxUses: Int? = null,
    val allowedDomains: List<String> = emptyList(),
    val blockedDomains: List<String> = emptyList(),
) {
    init {
        maxUses?.let { require(it > 0) { "maxUses must be positive" } }
        require(allowedDomains.none { it.isBlank() } && blockedDomains.none { it.isBlank() }) {
            "Search domains must not be blank"
        }
        require(allowedDomains.isEmpty() || blockedDomains.isEmpty()) {
            "Specify either allowedDomains or blockedDomains"
        }
    }
}

data class WebSource(val url: String, val title: String? = null) {
    init {
        require(url.isNotBlank()) { "Web source URL must not be blank" }
    }
}

/** Collects provider-reported URLs in encounter order, retaining the first available title. */
class WebSourceCollector {
    private val sources = linkedMapOf<String, WebSource>()

    fun add(url: String?, title: String? = null) {
        if (url.isNullOrBlank()) return
        val existing = sources[url]
        if (existing == null || (existing.title == null && !title.isNullOrBlank())) {
            sources[url] = WebSource(url, title?.takeIf { it.isNotBlank() })
        }
    }

    fun toList(): List<WebSource> = sources.values.toList()
}

fun ChatRequest.validateWebSearch(provider: ModelProvider) {
    if (webSearch == null) return
    require("web_search_options" !in providerOptions && "search_parameters" !in providerOptions) {
        "Typed web search cannot be combined with raw provider search controls"
    }
    if (Capability.WEB_SEARCH !in provider.capabilities) {
        throw UnsupportedCapabilityException(provider.id, Capability.WEB_SEARCH)
    }
}
