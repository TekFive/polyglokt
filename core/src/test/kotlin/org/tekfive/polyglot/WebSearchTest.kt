package org.tekfive.polyglot

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.test.*

class WebSearchTest {
    private val request = ChatRequest(ModelTarget(ProviderId("test"), "model"), listOf(Message.user("search")))

    @Test fun `options and source validation`() {
        assertNull(request.webSearch)
        assertTrue(ChatResponse(request.target, emptyList()).webSources.isEmpty())
        for (limit in listOf(0, -1)) assertFailsWith<IllegalArgumentException> { WebSearchOptions(limit) }
        assertFailsWith<IllegalArgumentException> { WebSearchOptions(allowedDomains = listOf(" ")) }
        assertFailsWith<IllegalArgumentException> { WebSearchOptions(blockedDomains = listOf("")) }
        assertFailsWith<IllegalArgumentException> { WebSearchOptions(1, listOf("a.test"), listOf("b.test")) }
        assertFailsWith<IllegalArgumentException> { WebSource(" ") }
    }

    @Test fun `router rejects unsupported search before dispatch`() = runBlocking {
        val provider = object : ChatProvider {
            override val id = request.target.provider
            override val capabilities = setOf(Capability.CHAT, Capability.STREAMING)
            override suspend fun complete(request: ChatRequest): ChatResponse = error("Unexpected dispatch")
        }
        val client = PolyglotClient(listOf(provider))
        val search = request.copy(webSearch = WebSearchOptions())
        assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { client.complete(search) }.capability)
        assertEquals(Capability.WEB_SEARCH, assertFailsWith<UnsupportedCapabilityException> { client.stream(search).toList() }.capability)
    }

    @Test fun `conversation forwards search on each turn and typed search rejects raw controls`() = runBlocking {
        val search = WebSearchOptions(1)
        val provider = object : ChatProvider {
            override val id = request.target.provider
            override val capabilities = setOf(Capability.CHAT, Capability.WEB_SEARCH)
            override suspend fun complete(request: ChatRequest): ChatResponse {
                assertEquals(search, request.webSearch)
                return ChatResponse(request.target, listOf(ContentPart.Text("ok")))
            }
        }
        val client = PolyglotClient(listOf(provider))
        for (key in listOf("web_search_options", "search_parameters")) {
            val raw = request.copy(providerOptions = buildJsonObject { put(key, "raw") })
            raw.validateWebSearch(provider)
            assertFailsWith<IllegalArgumentException> { client.complete(raw.copy(webSearch = search)) }
        }
        val conversation = Conversation(client, request.target, webSearch = search)
        repeat(2) { assertEquals("ok", conversation.say("search").text) }
    }
}
