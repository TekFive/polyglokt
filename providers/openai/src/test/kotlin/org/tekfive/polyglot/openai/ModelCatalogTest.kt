package org.tekfive.polyglot.openai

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
    fun `lists models from OpenAI models endpoint`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(
                MockResponse.Builder()
                    .setHeader("Content-Type", "application/json")
                    .body(
                        """{
                          "object": "list",
                          "data": [
                            {"id": "gpt-4.1", "object": "model", "created": 1744675200, "owned_by": "openai"},
                            {"id": "gpt-4o", "object": "model", "created": 1715367049, "owned_by": "system"}
                          ]
                        }""".trimIndent(),
                    )
                    .build(),
            )
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                assertTrue(Capability.MODEL_CATALOG in provider.capabilities)
                val models = PolyglotClient(listOf(provider)).listModels(OpenAiProvider.ID)
                assertEquals(2, models.size)
                assertEquals("gpt-4.1", models[0].id)
                assertEquals(1744675200L, models[0].createdAt)
                assertEquals("openai", models[0].ownedBy)
                assertNull(models[0].pricing)
                assertNull(models[0].contextLength)
                assertEquals("gpt-4o", models[1].id)

                val request = server.takeRequest()
                assertEquals("GET", request.method)
                assertEquals("/v1/models", request.url.encodedPath)
            }
        }
    }
}
