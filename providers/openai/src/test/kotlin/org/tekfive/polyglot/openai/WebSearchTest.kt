package org.tekfive.polyglot.openai

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    private val schema = buildJsonObject { put("type", "object"); put("description", "123") }
    private val request = ChatRequest(
        ModelTarget(OpenAiProvider.ID, "gpt-4.1"),
        listOf(Message.system("Return JSON"), Message(MessageRole.USER, listOf(ContentPart.Text("Find "), ContentPart.Text("news"))),
            Message(MessageRole.ASSISTANT, listOf(ContentPart.ToolCall("prior", "lookup", schema))),
            Message(MessageRole.TOOL, listOf(ContentPart.ToolResult("prior", "lookup", JsonPrimitive("ok"))))),
        options = GenerationOptions(temperature = 0.3, maxOutputTokens = 100, reasoningEffort = ReasoningEffort.HIGH,
            inferenceSpeed = InferenceSpeed.FAST),
        tools = listOf(ToolDefinition("lookup", "Lookup", schema)),
        toolChoice = ToolChoice.Named("lookup"),
        responseFormat = ResponseFormat.JsonSchema("answer", schema),
        webSearch = WebSearchOptions(2, allowedDomains = listOf("a.test")),
    )
    private val call = """{"type":"function_call","id":"fc","call_id":"call","name":"lookup","arguments":"{}","status":"completed"}"""
    private val result = """
        {"id":"r","status":"completed","object":"response","model":"gpt-4.1","service_tier":"default","output":[
          {"type":"web_search_call","id":"ws","status":"completed","action":{"type":"search","query":"q","sources":[
            {"type":"url","url":"https://a.test"},{"type":"url","url":"https://b.test"}]}},
          {"type":"message","id":"msg","role":"assistant","status":"completed","content":[
            {"type":"output_text","text":"{}","annotations":[
              {"type":"url_citation","url":"https://a.test","title":"A","start_index":0,"end_index":1},
              {"type":"url_citation","url":"https://c.test","title":"C","start_index":1,"end_index":2}]}]},$call],
          "usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":3},"output_tokens":5,
          "output_tokens_details":{"reasoning_tokens":2},"total_tokens":15}}
    """.trimIndent().replace("\n", "")
    private fun event(type: String, fields: String) = "event: $type\ndata: {\"type\":\"$type\",$fields}\n\n"
    private val stream = event("response.output_text.delta", """"output_index":1,"content_index":0,"item_id":"msg","delta":"{}","sequence_number":1""") +
        event("response.output_item.added", """"output_index":2,"item":$call,"sequence_number":2""") +
        event("response.function_call_arguments.delta", """"output_index":2,"item_id":"fc","delta":"{}","sequence_number":3""") +
        event("response.completed", """"response":$result,"sequence_number":4""")

    @Test fun `responses search maps history functions format options and source metadata`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                for (streaming in listOf(false, true)) {
                    server.enqueue(MockResponse.Builder().body(if (streaming) stream else result)
                        .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json").build())
                    val response = if (streaming) {
                        val events = provider.stream(request).toList()
                        assertEquals(listOf(StreamEvent.TextDelta("{}"), StreamEvent.ToolCallDelta(2, "call", "lookup"),
                            StreamEvent.ToolCallDelta(2, argumentsDelta = "{}")), events.dropLast(1))
                        assertIs<StreamEvent.Completed>(events.last()).response
                    } else provider.complete(request)
                    assertEquals("{}", response.text)
                    assertEquals(JsonObject(emptyMap()), response.structuredOutput)
                    assertEquals(listOf(ContentPart.ToolCall("call", "lookup", JsonObject(emptyMap()))), response.toolCalls)
                    assertEquals(FinishReason.TOOL_CALLS, response.finishReason)
                    assertEquals(Usage(10, 5, 2, 3), response.usage)
                    assertEquals("default", response.providerMetadata["serviceTier"])
                    assertEquals(listOf(WebSource("https://a.test", "A"), WebSource("https://b.test"),
                        WebSource("https://c.test", "C")), response.webSources)

                    val sent = server.takeRequest()
                    assertEquals("/v1/responses", sent.url.encodedPath)
                    val body = Json.parseToJsonElement(sent.body!!.utf8()).jsonObject
                    val tools = body.getValue("tools").jsonArray.map { it.jsonObject }.associateBy { it.getValue("type").jsonPrimitive.content }
                    assertEquals(JsonArray(listOf(JsonPrimitive("a.test"))), tools.getValue("web_search").getValue("filters").jsonObject["allowed_domains"])
                    assertEquals(schema, tools.getValue("function")["parameters"])
                    assertEquals("lookup", tools.getValue("function")["name"]?.jsonPrimitive?.content)
                    assertEquals(JsonArray(listOf(JsonPrimitive("web_search_call.action.sources"))), body["include"])
                    assertEquals(2, body["max_tool_calls"]?.jsonPrimitive?.int)
                    assertEquals("lookup", body["tool_choice"]?.jsonObject?.get("name")?.jsonPrimitive?.content)
                    val format = body.getValue("text").jsonObject.getValue("format").jsonObject
                    assertEquals("json_schema", format["type"]?.jsonPrimitive?.content)
                    assertEquals(schema, format["schema"])
                    assertEquals("high", body["reasoning"]?.jsonObject?.get("effort")?.jsonPrimitive?.content)
                    assertEquals("fast", body["service_tier"]?.jsonPrimitive?.content)
                    assertEquals(100, body["max_output_tokens"]?.jsonPrimitive?.int)
                    assertEquals(0.3, body["temperature"]?.jsonPrimitive?.double)
                    val input = body.getValue("input").jsonArray.map { it.jsonObject }
                    assertEquals(listOf("system", "user"), input.take(2).map { it.getValue("role").jsonPrimitive.content })
                    assertEquals("Find news", input[1]["content"]?.jsonPrimitive?.content)
                    assertEquals(listOf("function_call", "function_call_output"), input.drop(2).map { it.getValue("type").jsonPrimitive.content })
                    assertTrue(input.drop(2).all { it.getValue("call_id").jsonPrimitive.content == "prior" })
                }
            }
        }
    }

    @Test fun `incomplete and failed streams preserve the reason and error kind`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                val jsonRequest = request.copy(responseFormat = ResponseFormat.Json)
                val incomplete = """{"id":"r","status":"incomplete","output":[],"incomplete_details":{"reason":"max_output_tokens"}}"""
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "text/event-stream")
                    .body(event("response.incomplete", """"response":$incomplete,"sequence_number":1""")).build())
                assertEquals(FinishReason.MAX_TOKENS, assertIs<StreamEvent.Completed>(provider.stream(jsonRequest).toList().single()).response.finishReason)
                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                assertEquals("json_object", body.getValue("text").jsonObject.getValue("format").jsonObject.getValue("type").jsonPrimitive.content)

                val failed = """{"id":"r","status":"failed","error":{"code":"server_error","message":"Unavailable"}}"""
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "text/event-stream")
                    .body(event("response.failed", """"response":$failed,"sequence_number":1""")).build())
                assertEquals(ProviderErrorKind.PROVIDER_UNAVAILABLE, assertFailsWith<ProviderException> {
                    provider.stream(request).toList()
                }.kind)
            }
        }
    }
}
