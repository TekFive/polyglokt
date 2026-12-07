package org.tekfive.polyglot

import kotlinx.coroutines.test.runTest
import java.math.BigDecimal
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ModelCatalogTest {
    @Test
    fun `pricing computes per-million helpers preserving exact decimal precision`() {
        val pricing = ModelPricing(
            prompt = BigDecimal("0.000003"),
            completion = BigDecimal("0.000015"),
            internalReasoning = BigDecimal("0.000012"),
            inputCacheRead = BigDecimal("0.0000003"),
            inputCacheWrite = BigDecimal("0.00000375"),
        )

        assertEquals(0, BigDecimal("3").compareTo(pricing.promptPerMillion))
        assertEquals(0, BigDecimal("15").compareTo(pricing.completionPerMillion))
        assertEquals(0, BigDecimal("12").compareTo(pricing.internalReasoningPerMillion))
        assertEquals(0, BigDecimal("0.3").compareTo(pricing.inputCacheReadPerMillion))
        assertEquals(0, BigDecimal("3.75").compareTo(pricing.inputCacheWritePerMillion))
    }

    @Test
    fun `effective capability properties fall back to architecture and supported parameters`() {
        val model = ProviderModelInfo(
            id = "anthropic/claude-sonnet-4",
            architecture = ModelArchitecture(
                modality = "text+image->text",
                inputModalities = setOf("text", "image", "file"),
                outputModalities = setOf("text"),
            ),
            supportedParameters = setOf("tools", "structured_outputs", "reasoning"),
        )

        assertTrue(model.effectiveSupportsVision == true)
        assertTrue(model.effectiveSupportsDocuments == true)
        assertFalse(model.effectiveSupportsAudio == true)
        assertTrue(model.effectiveSupportsTools == true)
        assertTrue(model.effectiveSupportsStructuredOutput == true)
        assertTrue(model.effectiveSupportsReasoning == true)

        val minimal = ProviderModelInfo(id = "gpt-4o")
        assertNull(minimal.effectiveSupportsVision)
        assertNull(minimal.effectiveSupportsTools)
        assertNull(minimal.effectiveSupportsStructuredOutput)
        assertNull(minimal.effectiveSupportsReasoning)
        assertNull(minimal.effectiveSupportsDocuments)
        assertNull(minimal.effectiveSupportsAudio)
    }

    @Test
    fun `client delegates listModels and enforces capability and registration`() = runTest {
        val catalogId = ProviderId("catalog")
        val chatOnlyId = ProviderId("chat-only")
        val disabledId = ProviderId("disabled-catalog")

        val expected = listOf(ProviderModelInfo(id = "model-1", name = "Model 1", contextLength = 128_000))
        val catalogProvider = object : ModelCatalogProvider {
            override val id = catalogId
            override val capabilities = setOf(Capability.MODEL_CATALOG)
            override suspend fun listModels() = expected
        }
        val chatOnlyProvider = object : ChatProvider {
            override val id = chatOnlyId
            override val capabilities = setOf(Capability.CHAT)
            override suspend fun complete(request: ChatRequest) = error("unused")
        }
        val disabledCatalogProvider = object : ModelCatalogProvider {
            override val id = disabledId
            override val capabilities = emptySet<Capability>()
            override suspend fun listModels() = expected
        }

        val client = PolyglotClient(listOf(catalogProvider, chatOnlyProvider, disabledCatalogProvider))

        assertEquals(expected, client.listModels(catalogId))
        val missingInterface = assertFailsWith<UnsupportedCapabilityException> { client.listModels(chatOnlyId) }
        assertEquals(Capability.MODEL_CATALOG, missingInterface.capability)
        val missingCapability = assertFailsWith<UnsupportedCapabilityException> { client.listModels(disabledId) }
        assertEquals(Capability.MODEL_CATALOG, missingCapability.capability)
        assertFailsWith<ProviderNotRegisteredException> { client.listModels(ProviderId("missing")) }
    }
}
