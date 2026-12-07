package org.tekfive.polyglot.gemini

import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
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
    fun `lists models from Gemini models endpoint and strips models prefix`() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(
                MockResponse.Builder()
                    .setHeader("Content-Type", "application/json")
                    .body(
                        """{
                          "models": [
                            {
                              "name": "models/gemini-2.5-pro",
                              "displayName": "Gemini 2.5 Pro",
                              "description": "Most capable Gemini model",
                              "inputTokenLimit": 1048576,
                              "outputTokenLimit": 65536,
                              "temperature": 1.0,
                              "topP": 0.95,
                              "topK": 64,
                              "thinking": true
                            }
                          ]
                        }""".trimIndent(),
                    )
                    .build(),
            )
            GeminiProvider(GeminiConfig("secret", baseUrl = server.url("/").toString())).use { provider ->
                assertTrue(Capability.MODEL_CATALOG in provider.capabilities)
                val models = PolyglotClient(listOf(provider)).listModels(GeminiProvider.ID)
                assertEquals(1, models.size)
                val model = models.single()
                assertEquals("gemini-2.5-pro", model.id)
                assertEquals("models/gemini-2.5-pro", model.canonicalSlug)
                assertEquals("Gemini 2.5 Pro", model.name)
                assertEquals("Most capable Gemini model", model.description)
                assertEquals(1048576, model.contextLength)
                assertEquals(65536, model.maxOutputTokens)
                assertEquals(true, model.supportsReasoning)
                assertEquals(JsonPrimitive(64), model.defaultParameters["top_k"])
                assertNull(model.pricing)

                val request = server.takeRequest()
                assertEquals("GET", request.method)
                assertTrue(request.url.encodedPath.endsWith("/models"))
            }
        }
    }
}
