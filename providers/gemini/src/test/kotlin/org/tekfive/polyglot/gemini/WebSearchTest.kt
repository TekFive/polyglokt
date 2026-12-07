package org.tekfive.polyglot.gemini

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class WebSearchTest {
    private val first = """{"web":{"uri":"https://a.test"}}"""
    private val later = """{"web":{"uri":"https://b.test","title":"B"}},{"web":{"uri":"https://a.test","title":"A"}}"""
    private fun chunk(sources: String, text: String = "") = """{"candidates":[{$text"groundingMetadata":{"groundingChunks":[$sources]}}]}"""
    private val content = """"finishReason":"STOP","content":{"role":"model","parts":[{"text":"ok"}]},"""

    @Test fun `search coexists with functions and collects grounding across chunks`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                val request = ChatRequest(ModelTarget(provider.id, "gemini-test"), listOf(Message.user("search")),
                    tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                    webSearch = WebSearchOptions())
                for (streaming in listOf(false, true)) {
                    val body = if (streaming) "data: ${chunk(first, content)}\n\ndata: ${chunk(later)}\n\n"
                        else chunk("$first,$later", content)
                    server.enqueue(MockResponse.Builder().body(body)
                        .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json").build())
                    val response = if (streaming) assertIs<StreamEvent.Completed>(provider.stream(request).toList().last()).response
                        else provider.complete(request)
                    assertEquals("ok", response.text)
                    assertEquals(FinishReason.STOP, response.finishReason)
                    assertEquals(listOf(WebSource("https://a.test", "A"), WebSource("https://b.test", "B")), response.webSources)
                    val bodyJson = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                    val tools = bodyJson.getValue("tools").jsonArray
                    assertTrue(tools.any { "functionDeclarations" in it.jsonObject })
                    assertTrue(tools.any { "googleSearch" in it.jsonObject })
                    val toolConfig = bodyJson.getValue("toolConfig").jsonObject
                    assertEquals(JsonPrimitive(true), toolConfig["includeServerSideToolInvocations"])
                    assertNull(toolConfig["functionCallingConfig"])
                }
                for (unsupported in listOf(WebSearchOptions(1), WebSearchOptions(allowedDomains = listOf("a.test")),
                    WebSearchOptions(blockedDomains = listOf("b.test")))) {
                    assertFailsWith<IllegalArgumentException> { provider.complete(request.copy(webSearch = unsupported)) }
                }
                assertEquals(2, server.requestCount)
            }
        }
    }

    @Test fun `search with custom tools merges includeServerSideToolInvocations and toolChoice`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(chunk(first, content))
                        .build(),
                )
                val request = ChatRequest(
                    target = ModelTarget(provider.id, "gemini-3.8-flash"),
                    messages = listOf(Message.user("search and call lookup")),
                    tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                    toolChoice = ToolChoice.Named("lookup"),
                    webSearch = WebSearchOptions(),
                )

                provider.complete(request)

                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val toolConfig = body.getValue("toolConfig").jsonObject
                assertEquals(JsonPrimitive(true), toolConfig["includeServerSideToolInvocations"])
                val functionCallingConfig = toolConfig.getValue("functionCallingConfig").jsonObject
                assertEquals("ANY", functionCallingConfig.getValue("mode").jsonPrimitive.content)
                assertEquals(
                    listOf("lookup"),
                    functionCallingConfig.getValue("allowedFunctionNames").jsonArray.map { it.jsonPrimitive.content },
                )
            }
        }
    }

    @Test fun `standalone search without custom tools omits includeServerSideToolInvocations`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(chunk(first, content))
                        .build(),
                )
                val request = ChatRequest(
                    target = ModelTarget(provider.id, "gemini-3.8-flash"),
                    messages = listOf(Message.user("search only")),
                    webSearch = WebSearchOptions(),
                )

                val response = provider.complete(request)
                assertEquals("ok", response.text)
                assertEquals(listOf(WebSource("https://a.test", null)), response.webSources)

                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val tools = body.getValue("tools").jsonArray
                assertTrue(tools.any { "googleSearch" in it.jsonObject })
                assertNull(body["toolConfig"])
            }
        }
    }

    @Test fun `collects web sources from both groundingMetadata and server toolResponse`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                val responseBody = """
                    {
                      "candidates": [
                        {
                          "finishReason": "STOP",
                          "content": {
                            "role": "model",
                            "parts": [
                              {
                                "toolCall": {
                                  "id": "search-1",
                                  "toolType": "GOOGLE_SEARCH_WEB",
                                  "args": {"queries": ["latest kotlin"]}
                                }
                              },
                              {
                                "toolResponse": {
                                  "id": "search-1",
                                  "toolType": "GOOGLE_SEARCH_WEB",
                                  "response": {
                                    "results": [
                                      {"url": "https://a.test", "title": "A from toolResponse"},
                                      {"url": "https://c.test", "title": "C from toolResponse"}
                                    ]
                                  }
                                }
                              },
                              {"text": "Found it."}
                            ]
                          },
                          "groundingMetadata": {
                            "groundingChunks": [
                              {"web": {"uri": "https://a.test", "title": "A from grounding"}}
                            ]
                          }
                        }
                      ]
                    }
                """.trimIndent()
                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/json")
                        .body(responseBody)
                        .build(),
                )

                val response = provider.complete(
                    ChatRequest(
                        target = ModelTarget(provider.id, "gemini-3.8-flash"),
                        messages = listOf(Message.user("latest kotlin")),
                        tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                        webSearch = WebSearchOptions(),
                    ),
                )

                assertEquals("Found it.", response.text)
                assertEquals(
                    listOf(
                        WebSource("https://a.test", "A from grounding"),
                        WebSource("https://c.test", "C from toolResponse"),
                    ),
                    response.webSources,
                )
            }
        }
    }

    @Test fun `Vertex AI forwards excluded domains and omits includeServerSideToolInvocations with custom tools`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            val sdk = com.google.genai.Client.builder().vertexAI(true).project("test-project").location("global")
                .credentials(com.google.auth.oauth2.GoogleCredentials.create(
                    com.google.auth.oauth2.AccessToken("test-token", java.util.Date(System.currentTimeMillis() + 3600000)),
                ))
                .httpOptions(com.google.genai.types.HttpOptions.builder().baseUrl(server.url("/").toString()).build())
                .build()
            GeminiProvider(sdk, vertexAi = true).use { provider ->
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "application/json").body(chunk(first, content)).build())
                val request = ChatRequest(ModelTarget(provider.id, "gemini-test"), listOf(Message.user("search")),
                    tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                    webSearch = WebSearchOptions(blockedDomains = listOf("skip.test")))
                provider.complete(request)
                val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                val tools = body.getValue("tools").jsonArray
                assertTrue(tools.any { "functionDeclarations" in it.jsonObject })
                val search = tools.first { "googleSearch" in it.jsonObject }.jsonObject.getValue("googleSearch").jsonObject
                assertEquals(JsonArray(listOf(JsonPrimitive("skip.test"))), search["excludeDomains"])
                assertNull(body["toolConfig"])
            }
        }
    }

}
