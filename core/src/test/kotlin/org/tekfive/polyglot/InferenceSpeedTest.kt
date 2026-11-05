package org.tekfive.polyglot

import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.test.*

class InferenceSpeedTest {
    private val target = ModelTarget(ProviderId("test"), "model")
    private fun request(speed: InferenceSpeed?) = ChatRequest(target, listOf(Message.user("hi")),
        options = GenerationOptions(inferenceSpeed = speed))

    @Test fun `router rejects unsupported levels before complete or stream`() = runTest {
        var calls = 0
        val provider = object : ChatProvider {
            override val id = target.provider
            override val capabilities = setOf(Capability.CHAT, Capability.STREAMING)
            override suspend fun complete(request: ChatRequest): ChatResponse {
                calls++
                return ChatResponse(request.target, emptyList())
            }
            override fun stream(request: ChatRequest) = flowOf(StreamEvent.Completed(ChatResponse(request.target, emptyList()))).also { calls++ }
        }
        val client = PolyglotClient(listOf(provider))
        client.complete(request(null))
        assertEquals(1, calls)
        for (speed in InferenceSpeed.entries) {
            assertFailsWith<UnsupportedCapabilityException> { client.complete(request(speed)) }
            assertFailsWith<UnsupportedCapabilityException> { client.stream(request(speed)).toList() }
        }
        assertEquals(1, calls)
    }

    @Test fun `raw fields remain available only when typed speed is absent`() {
        val provider = object : ModelProvider {
            override val id = target.provider
            override val capabilities = setOf(Capability.INFERENCE_SPEED_FAST)
        }
        for (field in listOf("speed", "service_tier", "serviceTier", "performanceConfig", "performance_config", "performanceConfigLatency", "performance_config_latency")) {
            val raw = buildJsonObject { put(field, "raw") }
            request(null).copy(providerOptions = raw).validateInferenceSpeed(provider)
            assertFailsWith<IllegalArgumentException> { request(InferenceSpeed.FAST).copy(providerOptions = raw).validateInferenceSpeed(provider) }
        }
    }

    @Test fun `conversation and fallback retain speed and reasoning settings`() = runTest {
        val fallback = ModelTarget(ProviderId("fallback"), "other-model")
        val options = GenerationOptions(inferenceSpeed = InferenceSpeed.FAST, reasoningEffort = ReasoningEffort.HIGH)
        val seen = mutableListOf<ChatRequest>()
        fun provider(target: ModelTarget, fail: Boolean) = object : ChatProvider {
            override val id = target.provider
            override val capabilities = setOf(Capability.CHAT, Capability.INFERENCE_SPEED_FAST, Capability.REASONING)
            override suspend fun complete(request: ChatRequest): ChatResponse {
                seen += request
                if (fail) throw ProviderException(id, ProviderErrorKind.RATE_LIMIT, "busy")
                return ChatResponse(request.target, listOf(ContentPart.Text("ok")))
            }
        }
        val client = PolyglotClient(listOf(provider(target, true), provider(fallback, false)))
        val conversation = Conversation(client, target, fallbackTargets = listOf(fallback), options = options)
        assertEquals("ok", conversation.say("hello").text)
        assertEquals(listOf(target, fallback), seen.map { it.target })
        assertTrue(seen.all { it.options == options })
    }
}
