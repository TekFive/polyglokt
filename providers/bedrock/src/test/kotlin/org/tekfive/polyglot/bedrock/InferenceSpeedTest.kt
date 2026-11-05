package org.tekfive.polyglot.bedrock

import aws.sdk.kotlin.services.bedrockruntime.model.*
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.GenerationOptions
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.UnsupportedCapabilityException
import kotlin.test.*

class InferenceSpeedTest {
    private val target = ModelTarget(BedrockProvider.ID, "model")
    private fun request(speed: InferenceSpeed?) = ChatRequest(target, listOf(Message.user("hi")), options = GenerationOptions(inferenceSpeed = speed))

    @Test fun `maps top level service tier for converse and stream without model overrides`() {
        BedrockProvider(BedrockConfig("us-east-1")).use { provider ->
            with(provider) {
                for ((speed, wire) in listOf(null to null, InferenceSpeed.STANDARD to "default", InferenceSpeed.FAST to "priority")) {
                    val mapped = request(speed).toSdk()
                    val streamed = request(speed).toStreamSdk()
                    assertEquals(wire, mapped.serviceTier?.type?.value)
                    assertEquals(mapped.serviceTier, streamed.serviceTier)
                    assertNull(mapped.additionalModelRequestFields)
                    assertNull(mapped.performanceConfig)
                    assertEquals("model", mapped.modelId)
                }
            }
        }
    }

    @Test fun `reports actual tier rather than requested speed`() {
        BedrockProvider(BedrockConfig("us-east-1")).use { provider ->
            val response = ConverseResponse {
                output = ConverseOutput.Message(aws.sdk.kotlin.services.bedrockruntime.model.Message {
                    role = ConversationRole.Assistant
                    content = listOf(ContentBlock.Text("ok"))
                })
                stopReason = StopReason.EndTurn
                serviceTier = ServiceTier { type = ServiceTierType.Default }
            }
            with(provider) { assertEquals("default", response.toPolyglot(request(InferenceSpeed.FAST)).providerMetadata["serviceTier"]) }
        }
    }

    @Test fun `unsupported speed and raw serving controls are rejected`() {
        BedrockProvider(BedrockConfig("us-east-1")).use { provider ->
            with(provider) {
                assertFailsWith<UnsupportedCapabilityException> { request(InferenceSpeed.ULTRAFAST).toSdk() }
                assertFailsWith<UnsupportedCapabilityException> { request(InferenceSpeed.ULTRAFAST).toStreamSdk() }
                for (field in listOf("serviceTier", "performanceConfig")) {
                    val conflict = request(InferenceSpeed.FAST).copy(providerOptions = buildJsonObject { put(field, "raw") })
                    assertFailsWith<IllegalArgumentException> { conflict.toSdk() }
                    assertFailsWith<IllegalArgumentException> { conflict.toStreamSdk() }
                }
            }
        }
    }
}
