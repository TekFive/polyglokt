package org.tekfive.polyglot.grok

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    private val citations = """["https://a.test",{"url":"https://b.test","title":"B"}]"""
    private val annotations = """[{"type":"url_citation","url_citation":{"url":"https://a.test","title":"A"}},
        {"type":"url_citation","url_citation":{"url":"https://c.test","title":"C"}}]""".replace("\n", "")

    @Test fun `xAI sends search parameters and merges top level citations with annotations`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            val provider = GrokProvider(GrokConfig("secret", server.url("/").toString()))
            for (streaming in listOf(false, true)) {
                val options = if (streaming) WebSearchOptions(3, blockedDomains = listOf("skip.test"))
                    else WebSearchOptions(3, allowedDomains = listOf("a.test"))
                val request = ChatRequest(ModelTarget(provider.id, "test"), listOf(Message.user("search")), webSearch = options)
                val body = if (streaming) {
                    """data: {"choices":[],"citations":$citations}

data: {"choices":[{"delta":{"content":"ok","annotations":$annotations},"finish_reason":"stop"}]}

data: [DONE]

"""
                } else """{"choices":[{"message":{"content":"ok","annotations":$annotations},"finish_reason":"stop"}],"citations":$citations}"""
                server.enqueue(MockResponse.Builder().body(body)
                    .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json").build())
                val result = if (streaming) assertIs<StreamEvent.Completed>(provider.stream(request).toList().last()).response
                    else provider.complete(request)
                assertEquals("ok", result.text)
                assertEquals(listOf("A", "B", "C").map { WebSource("https://${it.lowercase()}.test", it) }, result.webSources)
                val sent = server.takeRequest()
                assertEquals("/v1/chat/completions", sent.url.encodedPath)
                val search = Json.parseToJsonElement(sent.body!!.utf8()).jsonObject.getValue("search_parameters").jsonObject
                assertEquals("auto", search["mode"]?.jsonPrimitive?.content)
                assertEquals(true, search["return_citations"]?.jsonPrimitive?.boolean)
                assertEquals(3, search["max_search_results"]?.jsonPrimitive?.int)
                val source = search.getValue("sources").jsonArray.single().jsonObject
                assertEquals("web", source["type"]?.jsonPrimitive?.content)
                assertEquals(options.allowedDomains, source["allowed_websites"]?.jsonArray.orEmpty().map { it.jsonPrimitive.content })
                assertEquals(options.blockedDomains, source["excluded_websites"]?.jsonArray.orEmpty().map { it.jsonPrimitive.content })
            }
        }
    }
}
