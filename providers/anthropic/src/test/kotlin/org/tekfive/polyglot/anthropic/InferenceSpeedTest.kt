package org.tekfive.polyglot.anthropic

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.*
import kotlin.test.*

class InferenceSpeedTest {
    private val target = ModelTarget(AnthropicProvider.ID, "test")
    private fun request(speed: InferenceSpeed?) = ChatRequest(target, listOf(Message.user("hi")),
        options = GenerationOptions(inferenceSpeed = speed, reasoningEffort = ReasoningEffort.HIGH))
    private val response = """{"id":"r","type":"message","role":"assistant","model":"test","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1,"speed":"standard"}}"""
    private val stream = """
        event: message_start
        data: {"type":"message_start","message":{"id":"r","type":"message","role":"assistant","model":"test","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0,"speed":"standard"}}}

        event: content_block_start
        data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

        event: content_block_delta
        data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}

        event: content_block_stop
        data: {"type":"content_block_stop","index":0}

        event: message_delta
        data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}

        event: message_stop
        data: {"type":"message_stop"}

    """.trimIndent() + "\n\n"

    @Test fun `speed maps independently of effort and response reports actual speed`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", baseUrl = server.url("/").toString(), maxRetries = 0)).use { provider ->
                for (streaming in listOf(false, true)) {
                    for (speed in listOf(null, InferenceSpeed.STANDARD, InferenceSpeed.FAST)) {
                        server.enqueue(MockResponse.Builder().body(if (streaming) stream else response)
                            .setHeader("Content-Type", if (streaming) "text/event-stream" else "application/json").build())
                        val result = if (streaming) assertIs<StreamEvent.Completed>(provider.stream(request(speed)).toList().last()).response else provider.complete(request(speed))
                        assertEquals("ok", result.text)
                        assertEquals("standard", result.providerMetadata["inferenceSpeed"])
                        val sent = server.takeRequest()
                        val body = Json.parseToJsonElement(sent.body!!.utf8()).jsonObject
                        assertEquals(speed?.name?.lowercase(), body["speed"]?.jsonPrimitive?.content)
                        assertEquals("high", body["output_config"]?.jsonObject?.get("effort")?.jsonPrimitive?.content)
                        assertEquals(if (speed == InferenceSpeed.FAST) "fast-mode-2026-02-01" else null, sent.headers["anthropic-beta"])
                    }
                }
            }
        }
    }

    @Test fun `unsupported speed and conflicts fail before HTTP`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", baseUrl = server.url("/").toString(), maxRetries = 0)).use { provider ->
                for (streaming in listOf(false, true)) {
                    assertFailsWith<UnsupportedCapabilityException> {
                        if (streaming) provider.stream(request(InferenceSpeed.ULTRAFAST)).toList() else provider.complete(request(InferenceSpeed.ULTRAFAST))
                    }
                    val conflict = request(InferenceSpeed.FAST).copy(providerOptions = buildJsonObject { put("speed", "standard") })
                    assertFailsWith<IllegalArgumentException> {
                        if (streaming) provider.stream(conflict).toList() else provider.complete(conflict)
                    }
                }
                assertEquals(0, server.requestCount)
            }
        }
    }
}
