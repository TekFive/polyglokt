package org.tekfive.polyglot.gemini

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.MessageRole
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.ToolDefinition
import org.tekfive.polyglot.WebSearchOptions
import java.util.Base64
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull

class ToolCallingTest {
    private val signature = Base64.getEncoder().encodeToString("opaque-thought-signature".toByteArray())
    private val tools = listOf(
        ToolDefinition("weather", "Get weather", buildJsonObject { put("type", "object") }),
        ToolDefinition("clock", "Get time", buildJsonObject { put("type", "object") }),
    )

    private val parallelToolCallBody = """
        {
          "candidates": [
            {
              "finishReason": "STOP",
              "content": {
                "role": "model",
                "parts": [
                  {"text": "Checking weather and time.", "thought": true},
                  {
                    "functionCall": {
                      "id": "call-1",
                      "name": "weather",
                      "args": {"city": "Chicago"}
                    },
                    "thoughtSignature": "$signature"
                  },
                  {
                    "functionCall": {
                      "id": "call-2",
                      "name": "clock",
                      "args": {"zone": "CST"}
                    }
                  }
                ]
              }
            }
          ]
        }
    """.trimIndent()

    private val finalAnswerBody = """
        {
          "candidates": [
            {
              "finishReason": "STOP",
              "content": {
                "role": "model",
                "parts": [{"text": "72F and 10:00 AM."}]
              }
            }
          ]
        }
    """.trimIndent()

    @Test
    fun `preserves thoughtSignature on tool calls in non-streaming and streaming responses`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                val request = ChatRequest(
                    target = ModelTarget(provider.id, "gemini-3-pro"),
                    messages = listOf(Message.user("Weather and time in Chicago?")),
                    tools = tools,
                )

                for (streaming in listOf(false, true)) {
                    val body = if (streaming) {
                        "data: ${parallelToolCallBody.replace("\n", "")}\n\n"
                    } else {
                        parallelToolCallBody
                    }
                    server.enqueue(
                        MockResponse.Builder()
                            .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json")
                            .body(body)
                            .build(),
                    )

                    val response = if (streaming) {
                        val events = provider.stream(request).toList()
                        assertIs<StreamEvent.Completed>(events.last()).response
                    } else {
                        provider.complete(request)
                    }

                    assertEquals(2, response.toolCalls.size)
                    assertEquals(
                        ContentPart.ToolCall(
                            id = "call-1",
                            name = "weather",
                            arguments = buildJsonObject { put("city", "Chicago") },
                            thoughtSignature = signature,
                        ),
                        response.toolCalls[0],
                    )
                    assertEquals(
                        ContentPart.ToolCall(
                            id = "call-2",
                            name = "clock",
                            arguments = buildJsonObject { put("zone", "CST") },
                            thoughtSignature = null,
                        ),
                        response.toolCalls[1],
                    )
                    server.takeRequest()
                }
            }
        }
    }

    @Test
    fun `replays thoughtSignature and coalesces consecutive tool messages into one user turn`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                val target = ModelTarget(provider.id, "gemini-3-pro")
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(parallelToolCallBody)
                        .build(),
                )
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(finalAnswerBody)
                        .build(),
                )

                val firstResponse = provider.complete(
                    ChatRequest(
                        target = target,
                        messages = listOf(
                            Message.system("Be concise."),
                            Message.user("Weather and time in Chicago?"),
                        ),
                        tools = tools,
                    ),
                )
                server.takeRequest()

                val secondResponse = provider.complete(
                    ChatRequest(
                        target = target,
                        messages = listOf(
                            Message.system("Be concise."),
                            Message.user("Weather and time in Chicago?"),
                            Message(MessageRole.ASSISTANT, firstResponse.content),
                            Message(
                                MessageRole.TOOL,
                                listOf(
                                    ContentPart.ToolResult(
                                        callId = firstResponse.toolCalls[0].id,
                                        name = firstResponse.toolCalls[0].name,
                                        result = buildJsonObject { put("tempF", 72) },
                                    ),
                                ),
                            ),
                            Message(
                                MessageRole.TOOL,
                                listOf(
                                    ContentPart.ToolResult(
                                        callId = firstResponse.toolCalls[1].id,
                                        name = firstResponse.toolCalls[1].name,
                                        result = JsonPrimitive("10:00 AM"),
                                    ),
                                ),
                            ),
                        ),
                        tools = tools,
                    ),
                )

                assertEquals("72F and 10:00 AM.", secondResponse.text)

                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val contents = body.getValue("contents").jsonArray
                assertEquals(3, contents.size)

                assertEquals("user", contents[0].jsonObject.getValue("role").jsonPrimitive.content)

                val modelTurn = contents[1].jsonObject
                assertEquals("model", modelTurn.getValue("role").jsonPrimitive.content)
                val modelParts = modelTurn.getValue("parts").jsonArray
                assertEquals(2, modelParts.size)
                assertEquals(signature, modelParts[0].jsonObject["thoughtSignature"]?.jsonPrimitive?.content)
                val firstCall = modelParts[0].jsonObject.getValue("functionCall").jsonObject
                assertEquals("call-1", firstCall["id"]?.jsonPrimitive?.content)
                assertEquals("weather", firstCall.getValue("name").jsonPrimitive.content)
                assertEquals("Chicago", firstCall.getValue("args").jsonObject.getValue("city").jsonPrimitive.content)

                assertNull(modelParts[1].jsonObject["thoughtSignature"])
                val secondCall = modelParts[1].jsonObject.getValue("functionCall").jsonObject
                assertEquals("call-2", secondCall["id"]?.jsonPrimitive?.content)
                assertEquals("clock", secondCall.getValue("name").jsonPrimitive.content)

                val toolTurn = contents[2].jsonObject
                assertEquals("user", toolTurn.getValue("role").jsonPrimitive.content)
                val toolParts = toolTurn.getValue("parts").jsonArray
                assertEquals(2, toolParts.size)

                val firstResponsePart = toolParts[0].jsonObject.getValue("functionResponse").jsonObject
                assertEquals("call-1", firstResponsePart["id"]?.jsonPrimitive?.content)
                assertEquals("weather", firstResponsePart.getValue("name").jsonPrimitive.content)
                assertEquals(72, firstResponsePart.getValue("response").jsonObject.getValue("tempF").jsonPrimitive.content.toInt())

                val secondResponsePart = toolParts[1].jsonObject.getValue("functionResponse").jsonObject
                assertEquals("call-2", secondResponsePart["id"]?.jsonPrimitive?.content)
                assertEquals("clock", secondResponsePart.getValue("name").jsonPrimitive.content)
                assertEquals("10:00 AM", secondResponsePart.getValue("response").jsonObject.getValue("result").jsonPrimitive.content)
            }
        }
    }

    @Test
    fun `keeps separate tool rounds distinct and does not merge tool responses with following user text`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(finalAnswerBody)
                        .build(),
                )

                val request = ChatRequest(
                    target = ModelTarget(provider.id, "gemini-3-pro"),
                    messages = listOf(
                        Message.user("First question"),
                        Message(
                            MessageRole.ASSISTANT,
                            listOf(ContentPart.ToolCall("c1", "weather", buildJsonObject {}, signature)),
                        ),
                        Message(
                            MessageRole.TOOL,
                            listOf(ContentPart.ToolResult("c1", "weather", JsonPrimitive("72F"))),
                        ),
                        Message(
                            MessageRole.ASSISTANT,
                            listOf(ContentPart.ToolCall("c2", "clock", buildJsonObject {}, signature)),
                        ),
                        Message(
                            MessageRole.TOOL,
                            listOf(ContentPart.ToolResult("c2", "clock", JsonPrimitive("10:00 AM"))),
                        ),
                        Message.user("Thanks, one more question."),
                    ),
                    tools = tools,
                )

                provider.complete(request)

                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val contents = body.getValue("contents").jsonArray
                assertEquals(
                    listOf("user", "model", "user", "model", "user", "user"),
                    contents.map { it.jsonObject.getValue("role").jsonPrimitive.content },
                )
                assertEquals(
                    "Thanks, one more question.",
                    contents[5].jsonObject.getValue("parts").jsonArray.single().jsonObject.getValue("text").jsonPrimitive.content,
                )
            }
        }
    }

    @Test
    fun `preserves server-side tool invocations for replay without exposing them as client tool calls`() = runBlocking {
        val searchSignature = Base64.getEncoder().encodeToString("server-search-signature".toByteArray())
        val functionSignature = Base64.getEncoder().encodeToString("client-function-signature".toByteArray())
        val mixedTurnBody = """
            {
              "candidates": [
                {
                  "finishReason": "STOP",
                  "content": {
                    "role": "model",
                    "parts": [
                      {"text": "Need to search first, then look up weather.", "thought": true},
                      {
                        "toolCall": {
                          "id": "srv-1",
                          "toolType": "GOOGLE_SEARCH_WEB",
                          "args": {"queries": ["northernmost city in US"]}
                        },
                        "thoughtSignature": "$searchSignature"
                      },
                      {
                        "toolResponse": {
                          "id": "srv-1",
                          "toolType": "GOOGLE_SEARCH_WEB",
                          "response": {
                            "results": [
                              {"url": "https://example.test/utqiagvik", "title": "Utqiagvik, Alaska"}
                            ]
                          }
                        }
                      },
                      {
                        "functionCall": {
                          "id": "call-1",
                          "name": "weather",
                          "args": {"city": "Utqiagvik"}
                        },
                        "thoughtSignature": "$functionSignature"
                      }
                    ]
                  }
                }
              ]
            }
        """.trimIndent()

        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                val target = ModelTarget(provider.id, "gemini-3.8-flash")
                val turn1Request = ChatRequest(
                    target = target,
                    messages = listOf(Message.user("Weather in the northernmost US city?")),
                    tools = tools,
                    webSearch = WebSearchOptions(),
                )

                for (streaming in listOf(false, true)) {
                    val turn1Body = if (streaming) {
                        "data: ${mixedTurnBody.replace("\n", "")}\n\n"
                    } else {
                        mixedTurnBody
                    }
                    server.enqueue(
                        MockResponse.Builder()
                            .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json")
                            .body(turn1Body)
                            .build(),
                    )
                    server.enqueue(
                        MockResponse.Builder()
                            .setHeader("Content-Type", "application/json")
                            .body(finalAnswerBody)
                            .build(),
                    )

                    val firstResponse = if (streaming) {
                        val events = provider.stream(turn1Request).toList()
                        val toolDeltas = events.filterIsInstance<StreamEvent.ToolCallDelta>()
                        assertEquals(1, toolDeltas.size)
                        assertEquals(0, toolDeltas[0].index)
                        assertEquals("call-1", toolDeltas[0].id)
                        assertEquals("weather", toolDeltas[0].name)
                        assertIs<StreamEvent.Completed>(events.last()).response
                    } else {
                        provider.complete(turn1Request)
                    }
                    server.takeRequest()

                    assertEquals(1, firstResponse.toolCalls.size)
                    assertEquals(
                        ContentPart.ToolCall(
                            id = "call-1",
                            name = "weather",
                            arguments = buildJsonObject { put("city", "Utqiagvik") },
                            thoughtSignature = functionSignature,
                        ),
                        firstResponse.toolCalls.single(),
                    )
                    assertEquals(3, firstResponse.content.size)
                    val serverCallPart = assertIs<ContentPart.ProviderData>(firstResponse.content[0])
                    assertEquals(GeminiProvider.ID, serverCallPart.provider)
                    assertEquals("toolCall", serverCallPart.type)
                    val serverResponsePart = assertIs<ContentPart.ProviderData>(firstResponse.content[1])
                    assertEquals(GeminiProvider.ID, serverResponsePart.provider)
                    assertEquals("toolResponse", serverResponsePart.type)
                    assertIs<ContentPart.ToolCall>(firstResponse.content[2])

                    val secondResponse = provider.complete(
                        ChatRequest(
                            target = target,
                            messages = listOf(
                                Message.user("Weather in the northernmost US city?"),
                                Message(MessageRole.ASSISTANT, firstResponse.content),
                                Message(
                                    MessageRole.TOOL,
                                    listOf(
                                        ContentPart.ToolResult(
                                            callId = "call-1",
                                            name = "weather",
                                            result = buildJsonObject { put("tempF", 15) },
                                        ),
                                    ),
                                ),
                            ),
                            tools = tools,
                            webSearch = WebSearchOptions(),
                        ),
                    )
                    assertEquals("72F and 10:00 AM.", secondResponse.text)

                    val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                    assertEquals(
                        JsonPrimitive(true),
                        body.getValue("toolConfig").jsonObject["includeServerSideToolInvocations"],
                    )
                    val contents = body.getValue("contents").jsonArray
                    assertEquals(3, contents.size)

                    val modelParts = contents[1].jsonObject.getValue("parts").jsonArray
                    assertEquals(3, modelParts.size)

                    val replayedToolCallPart = modelParts[0].jsonObject
                    assertEquals(searchSignature, replayedToolCallPart["thoughtSignature"]?.jsonPrimitive?.content)
                    val replayedToolCall = replayedToolCallPart.getValue("toolCall").jsonObject
                    assertEquals("srv-1", replayedToolCall.getValue("id").jsonPrimitive.content)
                    assertEquals("GOOGLE_SEARCH_WEB", replayedToolCall.getValue("toolType").jsonPrimitive.content)

                    val replayedToolResponsePart = modelParts[1].jsonObject
                    val replayedToolResponse = replayedToolResponsePart.getValue("toolResponse").jsonObject
                    assertEquals("srv-1", replayedToolResponse.getValue("id").jsonPrimitive.content)
                    assertEquals("GOOGLE_SEARCH_WEB", replayedToolResponse.getValue("toolType").jsonPrimitive.content)

                    val replayedFunctionCallPart = modelParts[2].jsonObject
                    assertEquals(functionSignature, replayedFunctionCallPart["thoughtSignature"]?.jsonPrimitive?.content)
                    val replayedFunctionCall = replayedFunctionCallPart.getValue("functionCall").jsonObject
                    assertEquals("call-1", replayedFunctionCall.getValue("id").jsonPrimitive.content)
                    assertEquals("weather", replayedFunctionCall.getValue("name").jsonPrimitive.content)
                }
            }
        }
    }

    @Test
    fun `preserves stream part order after server-side tool invocations and ignores foreign provider data`() = runBlocking {
        val chunk1 = """
            {"candidates":[{"content":{"role":"model","parts":[{"toolCall":{"id":"srv-1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}}]}}]}
        """.trimIndent()
        val chunk2 = """
            {"candidates":[{"content":{"role":"model","parts":[{"toolResponse":{"id":"srv-1","toolType":"GOOGLE_SEARCH_WEB","response":{"results":[]}}}]}}]}
        """.trimIndent()
        val chunk3 = """
            {"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"Final "},{"text":"answer."}]}}]}
        """.trimIndent()

        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "text/event-stream")
                        .body("data: $chunk1\n\ndata: $chunk2\n\ndata: $chunk3\n\n")
                        .build(),
                )
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(finalAnswerBody)
                        .build(),
                )

                val target = ModelTarget(provider.id, "gemini-3.8-flash")
                val events = provider.stream(
                    ChatRequest(
                        target = target,
                        messages = listOf(Message.user("hello")),
                        tools = tools,
                        webSearch = WebSearchOptions(),
                    ),
                ).toList()
                server.takeRequest()

                val streamed = assertIs<StreamEvent.Completed>(events.last()).response
                assertEquals("Final answer.", streamed.text)
                assertEquals(3, streamed.content.size)
                assertEquals("toolCall", assertIs<ContentPart.ProviderData>(streamed.content[0]).type)
                assertEquals("toolResponse", assertIs<ContentPart.ProviderData>(streamed.content[1]).type)
                assertEquals(ContentPart.Text("Final answer."), streamed.content[2])

                provider.complete(
                    ChatRequest(
                        target = target,
                        messages = listOf(
                            Message.user("hello"),
                            Message(
                                MessageRole.ASSISTANT,
                                listOf(
                                    ContentPart.ProviderData(ProviderId("other"), "opaque", buildJsonObject { put("k", "v") }),
                                    ContentPart.Text("Prior reply."),
                                ),
                            ),
                            Message.user("follow up"),
                        ),
                    ),
                )

                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val assistantParts = body.getValue("contents").jsonArray[1].jsonObject.getValue("parts").jsonArray
                assertEquals(1, assistantParts.size)
                assertEquals("Prior reply.", assistantParts.single().jsonObject.getValue("text").jsonPrimitive.content)
            }
        }
    }
}
