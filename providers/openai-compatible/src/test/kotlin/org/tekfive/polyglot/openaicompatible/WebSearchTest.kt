package org.tekfive.polyglot.openaicompatible

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    @Test fun `default compatible endpoints reject search before obtaining credentials`() = runBlocking {
        val provider = OpenAiCompatibleProvider(ProviderId("local"), AccessTokenProvider { error("Unexpected dispatch") }, "http://localhost")
        val request = ChatRequest(ModelTarget(provider.id, "test"), listOf(Message.user("search")), webSearch = WebSearchOptions())
        val client = PolyglotClient(listOf(provider))
        assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { client.complete(request) }.capability)
        assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { provider.complete(request) }.capability)
        assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { provider.stream(request).toList() }.capability)
    }
}
