package org.tekfive.polyglot.anthropic

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    private val serverTool = """{"type":"server_tool_use","id":"srv","name":"web_search","input":{}}"""
    private val result = """{"type":"web_search_tool_result","tool_use_id":"srv","content":[
        {"type":"web_search_result","url":"https://a.test","title":"","encrypted_content":"a"},
        {"type":"web_search_result","url":"https://b.test","title":"B","encrypted_content":"b"}]}""".replace("\n", "")
    private fun citation(domain: String) = """{"type":"web_search_result_location","url":"https://${domain.lowercase()}.test","title":"$domain","cited_text":"ok","encrypted_index":"idx"}"""
    private val textBlock = """{"type":"text","text":"ok","citations":[${citation("A")},${citation("C")}]}"""
    private fun message(content: String) = """{"id":"r","type":"message","role":"assistant","model":"test","content":[$content],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":2}}"""
    private fun stream() = buildString {
        fun event(type: String, fields: String = "") {
            append("event: $type\ndata: {\"type\":\"$type\"${if (fields.isEmpty()) "" else ",$fields"}}\n\n")
        }
        event("message_start", """"message":${message("")}""")
        fun block(index: Int, block: String, vararg deltas: String) {
            event("content_block_start", """"index":$index,"content_block":$block""")
            for (delta in deltas) event("content_block_delta", """"index":$index,"delta":$delta""")
            event("content_block_stop", """"index":$index""")
        }
        block(0, serverTool, """{"type":"input_json_delta","partial_json":"{\"query\":\"news\"}"}""")
        block(1, result)
        block(2, """{"type":"text","text":""}""", """{"type":"text_delta","text":"ok"}""",
            """{"type":"citations_delta","citation":${citation("A")}}""", """{"type":"citations_delta","citation":${citation("C")}}""")
        event("message_delta", """"delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}""")
        event("message_stop")
    }

    @Test fun `server tool results and text citations enrich the same ordered sources`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                for (streaming in listOf(false, true)) {
                    val options = if (streaming) WebSearchOptions(2, blockedDomains = listOf("b.test"))
                        else WebSearchOptions(2, allowedDomains = listOf("a.test"))
                    val request = ChatRequest(ModelTarget(provider.id, "test"), listOf(Message.user("search")),
                        tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                        webSearch = options)
                    server.enqueue(MockResponse.Builder()
                        .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json")
                        .body(if (streaming) stream() else message("$serverTool,$result,$textBlock")).build())
                    val response = if (streaming) {
                        val events = provider.stream(request).toList()
                        assertEquals(listOf(StreamEvent.TextDelta("ok")), events.dropLast(1))
                        assertIs<StreamEvent.Completed>(events.last()).response
                    } else provider.complete(request)
                    assertEquals("ok", response.text)
                    assertTrue(response.toolCalls.isEmpty())
                    assertEquals(listOf("A", "B", "C").map { WebSource("https://${it.lowercase()}.test", it) }, response.webSources)
                    val tools = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject.getValue("tools").jsonArray
                    assertEquals("lookup", tools.first().jsonObject["name"]?.jsonPrimitive?.content)
                    val search = tools.last().jsonObject
                    assertEquals("web_search_20250305", search["type"]?.jsonPrimitive?.content)
                    assertEquals("web_search", search["name"]?.jsonPrimitive?.content)
                    assertEquals(2, search["max_uses"]?.jsonPrimitive?.int)
                    assertEquals(options.allowedDomains, search["allowed_domains"]?.jsonArray.orEmpty().map { it.jsonPrimitive.content })
                    assertEquals(options.blockedDomains, search["blocked_domains"]?.jsonArray.orEmpty().map { it.jsonPrimitive.content })
                }
            }
        }
    }
}
