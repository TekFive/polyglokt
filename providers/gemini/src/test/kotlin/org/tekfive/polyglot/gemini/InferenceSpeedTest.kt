package org.tekfive.polyglot.gemini

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class InferenceSpeedTest {
    private val target = ModelTarget(GeminiProvider.ID, "test")
    private fun request(speed: InferenceSpeed?) = ChatRequest(target, listOf(Message.user("hi")), options = GenerationOptions(inferenceSpeed = speed))
    private val response = """{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"trafficType":"ON_DEMAND"}}"""

    @Test fun `developer API sends tier and captures actual tier for complete and stream`() = runTest {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig(apiKey = "secret", baseUrl = server.url("/").toString())).use { provider ->
                for (stream in listOf(false, true)) {
                    for ((speed, wire) in listOf(null to null, InferenceSpeed.STANDARD to "standard", InferenceSpeed.FAST to "priority")) {
                        server.enqueue(MockResponse.Builder().body(if (stream) "data: $response\n\n" else response)
                            .setHeader("Content-Type", if (stream) "text/event-stream" else "application/json")
                            .setHeader("x-gemini-service-tier", "standard").build())
                        val result = if (stream) assertIs<StreamEvent.Completed>(provider.stream(request(speed)).toList().last()).response else provider.complete(request(speed))
                        assertEquals("ok", result.text)
                        assertEquals("standard", result.providerMetadata["serviceTier"])
                        assertEquals("ON_DEMAND", result.providerMetadata["trafficType"])
                        val sent = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                        assertEquals(wire, sent["serviceTier"]?.jsonPrimitive?.content)
                    }
                }
            }
        }
    }

    @Test fun `vertex uses request headers and preserves default routing when unset`() = runTest {
        MockWebServer().use { server ->
            server.start()
            val sdk = com.google.genai.Client.builder().vertexAI(true).project("test-project").location("global")
                .credentials(com.google.auth.oauth2.GoogleCredentials.create(
                    com.google.auth.oauth2.AccessToken("test-token", java.util.Date(System.currentTimeMillis() + 3600000)),
                ))
                .httpOptions(com.google.genai.types.HttpOptions.builder().baseUrl(server.url("/").toString()).build())
                .build()
            GeminiProvider(sdk, vertexAi = true).use { provider ->
                for (stream in listOf(false, true)) {
                    for (speed in listOf(null, InferenceSpeed.STANDARD, InferenceSpeed.FAST)) {
                        server.enqueue(MockResponse.Builder().body(if (stream) "data: $response\n\n" else response)
                            .setHeader("Content-Type", if (stream) "text/event-stream" else "application/json").build())
                        val result = if (stream) assertIs<StreamEvent.Completed>(provider.stream(request(speed)).toList().last()).response else provider.complete(request(speed))
                        assertEquals("ok", result.text)
                        assertEquals("ON_DEMAND", result.providerMetadata["trafficType"])
                        assertNull(result.providerMetadata["serviceTier"])
                        val sent = server.takeRequest()
                        assertEquals(if (speed == null) null else "shared", sent.headers["X-Vertex-AI-LLM-Request-Type"])
                        assertEquals(if (speed == InferenceSpeed.FAST) "priority" else null, sent.headers["X-Vertex-AI-LLM-Shared-Request-Type"])
                        assertNull(Json.parseToJsonElement(sent.body!!.utf8()).jsonObject["serviceTier"])
                    }
                }
            }
        }
    }

    @Test fun `ultrafast and conflicts fail before HTTP`() = runTest {
        MockWebServer().use { server ->
            server.start()
            GeminiProvider(GeminiConfig(apiKey = "secret", baseUrl = server.url("/").toString())).use { provider ->
                for (stream in listOf(false, true)) {
                    assertFailsWith<UnsupportedCapabilityException> {
                        if (stream) provider.stream(request(InferenceSpeed.ULTRAFAST)).toList() else provider.complete(request(InferenceSpeed.ULTRAFAST))
                    }
                    val conflict = request(InferenceSpeed.FAST).copy(providerOptions = buildJsonObject { put("serviceTier", "flex") })
                    assertFailsWith<IllegalArgumentException> {
                        if (stream) provider.stream(conflict).toList() else provider.complete(conflict)
                    }
                }
                assertEquals(0, server.requestCount)
            }
        }
    }
}
