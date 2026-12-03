package org.tekfive.polyglot.openai

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class InferenceSpeedTest {
    private val server = MockWebServer()
    private val target = ModelTarget(OpenAiProvider.ID, "test")
    private fun request(speed: InferenceSpeed?) = ChatRequest(target, listOf(Message.user("hi")),
        options = GenerationOptions(inferenceSpeed = speed, reasoningEffort = ReasoningEffort.HIGH))

    @Test fun `maps speed independently of reasoning and reports actual tier in complete and stream`() = runTest {
        server.start()
        val provider = OpenAiProvider(OpenAiConfig("secret", baseUrl = server.url("/v1").toString(), maxRetries = 0))
        try {
            for (stream in listOf(false, true)) {
                for ((speed, wire) in listOf(null to null, InferenceSpeed.STANDARD to "default", InferenceSpeed.FAST to "fast")) {
                    // Deliberately report standard even when fast was requested.
                    val body = if (stream) """data: {"id":"r","object":"chat.completion.chunk","created":1,"model":"test","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}

data: {"id":"r","object":"chat.completion.chunk","created":1,"model":"test","choices":[],"service_tier":"default"}

data: [DONE]

""" else """{"id":"r","object":"chat.completion","created":1,"model":"test","service_tier":"default","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"""
                    server.enqueue(MockResponse.Builder().body(body).setHeader("Content-Type", if (stream) "text/event-stream" else "application/json").build())
                    val result = if (stream) assertIs<StreamEvent.Completed>(provider.stream(request(speed)).toList().last()).response
                        else provider.complete(request(speed))
                    assertEquals("ok", result.text)
                    assertEquals("default", result.providerMetadata["serviceTier"])
                    val recorded = server.takeRequest()
                    assertEquals("/v1/chat/completions", recorded.url.encodedPath)
                    val sent = Json.parseToJsonElement(recorded.body!!.utf8()).jsonObject
                    assertEquals(wire, sent["service_tier"]?.jsonPrimitive?.content)
                    assertEquals("high", sent["reasoning_effort"]?.jsonPrimitive?.content)
                    assertEquals("test", sent["model"]?.jsonPrimitive?.content)
                }
            }
        } finally { provider.close(); server.close() }
    }

    @Test fun `unsupported speed and raw conflicts fail before HTTP`() = runTest {
        server.start()
        val provider = OpenAiProvider(OpenAiConfig("secret", baseUrl = server.url("/v1").toString(), maxRetries = 0))
        try {
            for (stream in listOf(false, true)) {
                val unsupported = request(InferenceSpeed.ULTRAFAST)
                assertFailsWith<UnsupportedCapabilityException> {
                    if (stream) provider.stream(unsupported).toList() else provider.complete(unsupported)
                }
                val conflict = request(InferenceSpeed.FAST).copy(providerOptions = buildJsonObject { put("service_tier", "flex") })
                assertFailsWith<IllegalArgumentException> {
                    if (stream) provider.stream(conflict).toList() else provider.complete(conflict)
                }
            }
            assertEquals(0, server.requestCount)
        } finally { provider.close(); server.close() }
    }
}
