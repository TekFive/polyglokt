package org.tekfive.polyglot.anthropic

import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.PolyglotClient
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ModelCatalogTest {
    @Test
    fun `lists models and capabilities from Anthropic models endpoint`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(
                MockResponse.Builder()
                    .setHeader("Content-Type", "application/json")
                    .body(
                        """{
                          "data": [
                            {
                              "type": "model",
                              "id": "claude-sonnet-4-5-20250929",
                              "display_name": "Claude Sonnet 4.5",
                              "created_at": "2025-09-29T00:00:00Z",
                              "max_input_tokens": 200000,
                              "max_tokens": 64000,
                              "capabilities": {
                                "image_input": {"supported": true},
                                "pdf_input": {"supported": true},
                                "structured_outputs": {"supported": true},
                                "thinking": {"supported": true, "types": {"adaptive": {"supported": true}, "enabled": {"supported": true}}}
                              }
                            }
                          ],
                          "has_more": false,
                          "first_id": "claude-sonnet-4-5-20250929",
                          "last_id": "claude-sonnet-4-5-20250929"
                        }""".trimIndent(),
                    )
                    .build(),
            )
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                assertTrue(Capability.MODEL_CATALOG in provider.capabilities)
                val models = PolyglotClient(listOf(provider)).listModels(AnthropicProvider.ID)
                assertEquals(1, models.size)
                val model = models.single()
                assertEquals("claude-sonnet-4-5-20250929", model.id)
                assertEquals("Claude Sonnet 4.5", model.name)
                assertEquals(1759104000L, model.createdAt)
                assertEquals(200000, model.contextLength)
                assertEquals(64000, model.maxOutputTokens)
                assertEquals(true, model.supportsVision)
                assertEquals(true, model.supportsDocuments)
                assertEquals(true, model.supportsStructuredOutput)
                assertEquals(true, model.supportsReasoning)
                assertNull(model.pricing)

                val request = server.takeRequest()
                assertEquals("GET", request.method)
                assertEquals("/v1/models", request.url.encodedPath)
            }
        }
    }
}
