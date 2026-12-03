package org.tekfive.polyglot.bedrock

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    @Test fun `Bedrock rejects native web search before calling Converse`() = runBlocking {
        BedrockProvider(BedrockConfig("us-east-1")).use { provider ->
            val request = ChatRequest(ModelTarget(provider.id, "model"), listOf(Message.user("search")), webSearch = WebSearchOptions())
            val router = PolyglotClient(listOf(provider))
            assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { router.complete(request) }.capability)
            assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { provider.complete(request) }.capability)
            assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { provider.stream(request).toList() }.capability)
        }
    }
}
