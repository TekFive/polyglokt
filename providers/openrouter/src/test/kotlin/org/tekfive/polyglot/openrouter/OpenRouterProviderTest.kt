package org.tekfive.polyglot.openrouter

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.OkHttpClient
import org.tekfive.polyglot.AccessTokenProvider
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.ContentSource
import org.tekfive.polyglot.EmbeddingRequest
import org.tekfive.polyglot.FinishReason
import org.tekfive.polyglot.GenerationOptions
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.MessageRole
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.PolyglotClient
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.ReasoningEffort
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.StreamEvent
import org.tekfive.polyglot.ToolDefinition
import org.tekfive.polyglot.WebSearchOptions
import org.tekfive.polyglot.WebSource
import java.math.BigDecimal
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class OpenRouterProviderTest {
    private val server = MockWebServer()

    @BeforeTest
    fun setUp() {
        server.start()
    }

    @AfterTest
    fun tearDown() {
        server.close()
    }

    @Test
    fun `sends full routing options, attribution headers, top-level config, and merges per-request overrides`() = runTest {
        server.enqueue(
            MockResponse.Builder().code(200).body(
                """{"id":"gen-1","model":"anthropic/claude-sonnet-4","provider":"Anthropic","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"cost":0.000105}}""",
            ).build(),
        )
        val provider = OpenRouterProvider(
            OpenRouterConfig(
                apiKey = "or-secret",
                baseUrl = server.url("/api/v1").toString(),
                appUrl = "https://example.com",
                appName = "My App",
                routing = OpenRouterRouting(
                    dataCollection = OpenRouterDataCollection.DENY,
                    zdr = true,
                    only = listOf("Anthropic", "Amazon Bedrock"),
                    ignore = listOf("Together"),
                    order = listOf("Anthropic", "Amazon Bedrock"),
                    allowFallbacks = false,
                    requireParameters = true,
                    sort = OpenRouterProviderSort.LATENCY,
                    quantizations = listOf("bf16", "fp16"),
                    maxPrice = OpenRouterMaxPrice.fromDoubles(prompt = 3.0, completion = 15.0, image = 0.01, request = 0.005),
                    enforceDistillableText = true,
                ),
                transforms = listOf("middle-out"),
                models = listOf("anthropic/claude-sonnet-4", "openai/gpt-4.1"),
                route = "fallback",
                user = "user-42",
            ),
        )

        val response = provider.use {
            it.complete(
                ChatRequest(
                    target = ModelTarget(OpenRouterProvider.ID, "anthropic/claude-sonnet-4"),
                    messages = listOf(Message.user("hi")),
                    providerOptions = buildJsonObject {
                        put("provider", buildJsonObject {
                            put("sort", "throughput")
                            put("allow_fallbacks", true)
                        })
                    },
                ),
            )
        }

        assertEquals("ok", response.text)
        assertEquals("gen-1", response.providerMetadata["requestId"])
        assertEquals("anthropic/claude-sonnet-4", response.providerMetadata["reportedModel"])
        assertEquals("Anthropic", response.providerMetadata["upstreamProvider"])
        assertEquals("0.000105", response.providerMetadata["costUsd"])

        val recorded = server.takeRequest()
        assertEquals("/api/v1/chat/completions", recorded.url.encodedPath)
        assertEquals("Bearer or-secret", recorded.headers["Authorization"])
        assertEquals("https://example.com", recorded.headers["HTTP-Referer"])
        assertEquals("My App", recorded.headers["X-Title"])
        assertEquals("My App", recorded.headers["X-OpenRouter-Title"])

        val body = Json.parseToJsonElement(recorded.body!!.utf8()).jsonObject
        val routing = body["provider"]!!.jsonObject
        assertEquals("deny", routing["data_collection"]!!.jsonPrimitive.content)
        assertEquals(true, routing["zdr"]!!.jsonPrimitive.boolean)
        assertEquals(listOf("Anthropic", "Amazon Bedrock"), routing["only"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals(listOf("Together"), routing["ignore"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals(listOf("Anthropic", "Amazon Bedrock"), routing["order"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals(true, routing["allow_fallbacks"]!!.jsonPrimitive.boolean)
        assertEquals(true, routing["require_parameters"]!!.jsonPrimitive.boolean)
        assertEquals("throughput", routing["sort"]!!.jsonPrimitive.content)
        assertEquals(listOf("bf16", "fp16"), routing["quantizations"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals(true, routing["enforce_distillable_text"]!!.jsonPrimitive.boolean)

        val maxPrice = routing["max_price"]!!.jsonObject
        assertEquals(3.0, maxPrice["prompt"]!!.jsonPrimitive.double)
        assertEquals(15.0, maxPrice["completion"]!!.jsonPrimitive.double)
        assertEquals(0.01, maxPrice["image"]!!.jsonPrimitive.double)
        assertEquals(0.005, maxPrice["request"]!!.jsonPrimitive.double)

        assertEquals(listOf("middle-out"), body["transforms"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals(listOf("anthropic/claude-sonnet-4", "openai/gpt-4.1"), body["models"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals("fallback", body["route"]!!.jsonPrimitive.content)
        assertEquals("user-42", body["user"]!!.jsonPrimitive.content)
    }

    @Test
    fun `auto-injects require_parameters when tools, structured output, or reasoning are requested`() = runTest {
        val provider = OpenRouterProvider(
            OpenRouterConfig(apiKey = "or-secret", baseUrl = server.url("/api/v1").toString()),
        )
        provider.use {
            val requests = listOf(
                ChatRequest(ModelTarget(OpenRouterProvider.ID, "m"), listOf(Message.user("plain"))),
                ChatRequest(
                    ModelTarget(OpenRouterProvider.ID, "m"),
                    listOf(Message.user("tool")),
                    tools = listOf(ToolDefinition("lookup", "Lookup", buildJsonObject { put("type", "object") })),
                ),
                ChatRequest(
                    ModelTarget(OpenRouterProvider.ID, "m"),
                    listOf(Message.user("json")),
                    responseFormat = ResponseFormat.Json,
                ),
                ChatRequest(
                    ModelTarget(OpenRouterProvider.ID, "m"),
                    listOf(Message.user("think")),
                    options = GenerationOptions(reasoningEffort = ReasoningEffort.HIGH),
                ),
                ChatRequest(
                    ModelTarget(OpenRouterProvider.ID, "m"),
                    listOf(Message.user("override")),
                    responseFormat = ResponseFormat.Json,
                    providerOptions = buildJsonObject {
                        put("provider", buildJsonObject { put("require_parameters", false) })
                    },
                ),
            )

            requests.forEach { req ->
                server.enqueue(
                    MockResponse.Builder().code(200).body("""{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}""").build(),
                )
                it.complete(req)
            }

            val plainBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            assertNull(plainBody["provider"])

            val toolBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            assertEquals(true, toolBody["provider"]!!.jsonObject["require_parameters"]!!.jsonPrimitive.boolean)

            val jsonBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            assertEquals(true, jsonBody["provider"]!!.jsonObject["require_parameters"]!!.jsonPrimitive.boolean)

            val reasoningBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            assertEquals(true, reasoningBody["provider"]!!.jsonObject["require_parameters"]!!.jsonPrimitive.boolean)
            assertEquals("high", reasoningBody["reasoning"]!!.jsonObject["effort"]!!.jsonPrimitive.content)

            val overrideBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            assertEquals(false, overrideBody["provider"]!!.jsonObject["require_parameters"]!!.jsonPrimitive.boolean)
        }
    }

    @Test
    fun `serializes PDF documents as file parts and defaults pdfEngine to native under ZDR or deny data collection`() = runTest {
        val pdfMessage = Message(
            MessageRole.USER,
            listOf(
                ContentPart.Text("Summarize"),
                ContentPart.Document(ContentSource.Base64("JVBERi0xLjQ=", "application/pdf")),
            ),
        )

        // ZDR defaults pdfEngine to native without explicit pdfEngine configured
        val zdrProvider = OpenRouterProvider(
            OpenRouterConfig(
                apiKey = "or-secret",
                baseUrl = server.url("/api/v1").toString(),
                routing = OpenRouterRouting(zdr = true),
            ),
        )
        zdrProvider.use { provider ->
            server.enqueue(MockResponse.Builder().code(200).body("""{"choices":[{"message":{"content":"summary"}}]}""").build())
            provider.complete(ChatRequest(ModelTarget(OpenRouterProvider.ID, "anthropic/claude-sonnet-4"), listOf(pdfMessage)))

            val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            val parts = body["messages"]!!.jsonArray[0].jsonObject["content"]!!.jsonArray
            val filePart = parts[1].jsonObject
            assertEquals("file", filePart["type"]!!.jsonPrimitive.content)
            assertEquals("document.pdf", filePart["file"]!!.jsonObject["filename"]!!.jsonPrimitive.content)
            assertEquals("data:application/pdf;base64,JVBERi0xLjQ=", filePart["file"]!!.jsonObject["file_data"]!!.jsonPrimitive.content)

            val plugins = body["plugins"]!!.jsonArray
            val parser = plugins.single().jsonObject
            assertEquals("file-parser", parser["id"]!!.jsonPrimitive.content)
            assertEquals("native", parser["pdf"]!!.jsonObject["engine"]!!.jsonPrimitive.content)
        }

        // Explicit pdfEngine is honored when set
        val mistralProvider = OpenRouterProvider(
            OpenRouterConfig(
                apiKey = "or-secret",
                baseUrl = server.url("/api/v1").toString(),
                pdfEngine = OpenRouterPdfEngine.MISTRAL_OCR,
            ),
        )
        mistralProvider.use { provider ->
            server.enqueue(MockResponse.Builder().code(200).body("""{"choices":[{"message":{"content":"summary"}}]}""").build())
            provider.complete(ChatRequest(ModelTarget(OpenRouterProvider.ID, "openai/gpt-4o"), listOf(pdfMessage)))

            val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            val parser = body["plugins"]!!.jsonArray.single().jsonObject
            assertEquals("mistral-ocr", parser["pdf"]!!.jsonObject["engine"]!!.jsonPrimitive.content)
        }
    }

    @Test
    fun `preserves reasoning_details across multi-turn tool calls in both complete and stream`() = runTest {
        val provider = OpenRouterProvider(
            OpenRouterConfig(apiKey = "or-secret", baseUrl = server.url("/api/v1").toString()),
        )
        provider.use {
            // 1. Non-streaming response returning reasoning_details + tool_call
            server.enqueue(
                MockResponse.Builder().code(200).body(
                    """{
                      "id":"gen-1",
                      "model":"anthropic/claude-sonnet-4",
                      "provider":"Anthropic",
                      "choices":[{
                        "message":{
                          "role":"assistant",
                          "content":null,
                          "reasoning":"Need to check weather",
                          "reasoning_details":[{"type":"reasoning.text","text":"Need to check weather","signature":"sig-abc","index":0}],
                          "tool_calls":[{"id":"call-1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"NYC\"}"}}]
                        },
                        "finish_reason":"tool_calls"
                      }]
                    }""".trimIndent(),
                ).build(),
            )

            val turn1 = it.complete(
                ChatRequest(
                    target = ModelTarget(OpenRouterProvider.ID, "anthropic/claude-sonnet-4"),
                    messages = listOf(Message.user("Weather in NYC?")),
                    options = GenerationOptions(reasoningEffort = ReasoningEffort.MEDIUM),
                    tools = listOf(ToolDefinition("weather", "Weather", buildJsonObject { put("type", "object") })),
                ),
            )

            assertEquals("Need to check weather", turn1.reasoning)
            val providerData = turn1.content.filterIsInstance<ContentPart.ProviderData>().single()
            assertEquals(OpenRouterProvider.ID, providerData.provider)
            assertEquals(OpenRouterProvider.REASONING_DETAILS_TYPE, providerData.type)
            assertEquals("sig-abc", providerData.data.jsonArray[0].jsonObject["signature"]!!.jsonPrimitive.content)

            // 2. Echo assistant turn back on next request
            server.enqueue(
                MockResponse.Builder().code(200).body(
                    """{"choices":[{"message":{"content":"It is 72F"},"finish_reason":"stop"}]}""",
                ).build(),
            )
            it.complete(
                ChatRequest(
                    target = ModelTarget(OpenRouterProvider.ID, "anthropic/claude-sonnet-4"),
                    messages = listOf(
                        Message.user("Weather in NYC?"),
                        Message(MessageRole.ASSISTANT, turn1.content),
                        Message(MessageRole.TOOL, listOf(ContentPart.ToolResult("call-1", "weather", JsonPrimitive("72F")))),
                    ),
                ),
            )

            server.takeRequest() // consume turn 1
            val turn2Body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
            val echoedAssistant = turn2Body["messages"]!!.jsonArray[1].jsonObject
            assertFalse("content" in echoedAssistant)
            val echoedDetails = echoedAssistant["reasoning_details"]!!.jsonArray
            assertEquals("sig-abc", echoedDetails[0].jsonObject["signature"]!!.jsonPrimitive.content)

            // 3. Streaming accumulation of reasoning_details + metadata
            server.enqueue(
                MockResponse.Builder().setHeader("Content-Type", "text/event-stream").body(
                    """data: {"id":"gen-stream","model":"anthropic/claude-sonnet-4","provider":"Anthropic","choices":[{"delta":{"reasoning":"Step 1. ","reasoning_details":[{"type":"reasoning.text","text":"Step 1. ","index":0}]}}]}

data: {"choices":[{"delta":{"reasoning":"Step 2.","reasoning_details":[{"type":"reasoning.text","text":"Step 2.","signature":"sig-stream","index":0}]}}]}

data: {"choices":[{"delta":{"content":"Done","reasoning_details":[{"type":"reasoning.encrypted","data":"ENC123","id":"rs_1","index":1}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":8,"cost":0.00042}}

data: [DONE]

""",
                ).build(),
            )

            val events = it.stream(
                ChatRequest(
                    target = ModelTarget(OpenRouterProvider.ID, "anthropic/claude-sonnet-4"),
                    messages = listOf(Message.user("Stream please")),
                    options = GenerationOptions(reasoningEffort = ReasoningEffort.HIGH),
                ),
            ).toList()

            val completed = assertIs<StreamEvent.Completed>(events.last()).response
            assertEquals("Done", completed.text)
            assertEquals("Step 1. Step 2.", completed.reasoning)
            assertEquals("Anthropic", completed.providerMetadata["upstreamProvider"])
            assertEquals("0.00042", completed.providerMetadata["costUsd"])
            assertEquals("anthropic/claude-sonnet-4", completed.providerMetadata["reportedModel"])
            val streamedDetails = completed.content.filterIsInstance<ContentPart.ProviderData>().single().data.jsonArray
            assertEquals(2, streamedDetails.size)
            assertEquals("Step 1. Step 2.", streamedDetails[0].jsonObject["text"]!!.jsonPrimitive.content)
            assertEquals("sig-stream", streamedDetails[0].jsonObject["signature"]!!.jsonPrimitive.content)
            assertEquals("ENC123", streamedDetails[1].jsonObject["data"]!!.jsonPrimitive.content)
        }
    }

    @Test
    fun `merges web search plugin with file-parser plugin and parses url_citation annotations`() = runTest {
        server.enqueue(
            MockResponse.Builder().code(200).body(
                """{
                  "id":"gen-web",
                  "provider":"OpenAI",
                  "choices":[{
                    "message":{
                      "content":"Answer with citations",
                      "annotations":[
                        {"type":"url_citation","url_citation":{"url":"https://docs.openrouter.ai","title":"OpenRouter Docs"}},
                        {"type":"url_citation","url_citation":{"url":"https://example.org/news","title":"News"}}
                      ]
                    },
                    "finish_reason":"stop"
                  }]
                }""".trimIndent(),
            ).build(),
        )
        val provider = OpenRouterProvider(
            OpenRouterConfig(
                apiKey = "or-secret",
                baseUrl = server.url("/api/v1").toString(),
                routing = OpenRouterRouting(dataCollection = OpenRouterDataCollection.DENY),
                webSearchEngine = OpenRouterWebSearchEngine(
                    engine = OpenRouterWebSearchEngine.ENGINE_EXA,
                    maxResults = 3,
                    searchContextSize = OpenRouterWebSearchEngine.CONTEXT_HIGH,
                    searchPrompt = "Cite sources clearly.",
                ),
            ),
        )

        val response = provider.use {
            PolyglotClient(listOf(it)).complete(
                ChatRequest(
                    target = ModelTarget(OpenRouterProvider.ID, "openai/gpt-4.1"),
                    messages = listOf(
                        Message(
                            MessageRole.USER,
                            listOf(
                                ContentPart.Text("Check this PDF and search"),
                                ContentPart.Document(ContentSource.Base64("JVBERi0=", "application/pdf")),
                            ),
                        ),
                    ),
                    webSearch = WebSearchOptions(maxUses = 5, allowedDomains = listOf("openrouter.ai")),
                    providerOptions = buildJsonObject {
                        put("plugins", buildJsonArray {
                            add(buildJsonObject { put("id", "response-healing") })
                        })
                    },
                ),
            )
        }

        assertEquals(
            listOf(
                WebSource("https://docs.openrouter.ai", "OpenRouter Docs"),
                WebSource("https://example.org/news", "News"),
            ),
            response.webSources,
        )

        val body = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
        assertNull(body["search_parameters"])
        assertEquals("high", body["web_search_options"]!!.jsonObject["search_context_size"]!!.jsonPrimitive.content)

        val pluginsById = body["plugins"]!!.jsonArray.associate { it.jsonObject["id"]!!.jsonPrimitive.content to it.jsonObject }
        assertEquals(setOf("response-healing", "file-parser", "web"), pluginsById.keys)
        assertEquals("native", pluginsById.getValue("file-parser")["pdf"]!!.jsonObject["engine"]!!.jsonPrimitive.content)
        val webPlugin = pluginsById.getValue("web")
        assertEquals("exa", webPlugin["engine"]!!.jsonPrimitive.content)
        assertEquals(5, webPlugin["max_results"]!!.jsonPrimitive.int)
        assertEquals(listOf("openrouter.ai"), webPlugin["include_domains"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertEquals("Cite sources clearly.", webPlugin["search_prompt"]!!.jsonPrimitive.content)
    }

    @Test
    fun `maps HTTP 402, HTTP 200 error payloads, and SSE error events cleanly`() = runTest {
        val provider = OpenRouterProvider(
            OpenRouterConfig(apiKey = "or-secret", baseUrl = server.url("/api/v1").toString()),
        )
        provider.use {
            server.enqueue(
                MockResponse.Builder().code(402).body(
                    """{"error":{"code":402,"message":"Insufficient credits"}}""",
                ).build(),
            )
            val err402 = assertFailsWith<ProviderException> {
                it.complete(ChatRequest(ModelTarget(OpenRouterProvider.ID, "m"), listOf(Message.user("hi"))))
            }
            assertEquals(ProviderErrorKind.PERMISSION, err402.kind)
            assertFalse(err402.retryable)

            server.enqueue(
                MockResponse.Builder().code(200).body(
                    """{"error":{"code":502,"message":"Provider returned error","metadata":{"provider_name":"Fireworks","raw":"model overloaded"}}}""",
                ).build(),
            )
            val err200 = assertFailsWith<ProviderException> {
                it.complete(ChatRequest(ModelTarget(OpenRouterProvider.ID, "m"), listOf(Message.user("hi"))))
            }
            assertEquals(ProviderErrorKind.PROVIDER_UNAVAILABLE, err200.kind)
            assertEquals(502, err200.statusCode)
            assertTrue(err200.retryable)
            assertTrue(err200.message!!.contains("Fireworks"))
            assertTrue(err200.message!!.contains("model overloaded"))

            server.enqueue(
                MockResponse.Builder().setHeader("Content-Type", "text/event-stream").body(
                    """data: {"error":{"code":503,"message":"Upstream unavailable","metadata":{"provider_name":"DeepInfra"}}}

""",
                ).build(),
            )
            val errSse = assertFailsWith<ProviderException> {
                it.stream(ChatRequest(ModelTarget(OpenRouterProvider.ID, "m"), listOf(Message.user("hi")))).toList()
            }
            assertEquals(ProviderErrorKind.PROVIDER_UNAVAILABLE, errSse.kind)
            assertEquals(503, errSse.statusCode)
            assertTrue(errSse.message!!.contains("DeepInfra"))
        }
    }

    @Test
    fun `parses full OpenRouter models catalog including pricing, architecture, top_provider, and parameters`() = runTest {
        server.enqueue(
            MockResponse.Builder().code(200).body(
                """{
                  "data": [
                    {
                      "id": "anthropic/claude-sonnet-4",
                      "canonical_slug": "anthropic/claude-4-sonnet-20250522",
                      "hugging_face_id": "",
                      "name": "Anthropic: Claude Sonnet 4",
                      "created": 1747930371,
                      "description": "Balanced intelligence and speed.",
                      "context_length": 200000,
                      "architecture": {
                        "modality": "text+image->text",
                        "input_modalities": ["file", "image", "text"],
                        "output_modalities": ["text"],
                        "tokenizer": "Claude",
                        "instruct_type": null
                      },
                      "pricing": {
                        "prompt": "0.000003",
                        "completion": "0.000015",
                        "request": "0",
                        "image": "0.0048",
                        "web_search": "0.01",
                        "internal_reasoning": "0.000015",
                        "input_cache_read": "0.0000003",
                        "input_cache_write": "0.00000375"
                      },
                      "top_provider": {
                        "context_length": 200000,
                        "max_completion_tokens": 64000,
                        "is_moderated": false
                      },
                      "per_request_limits": {
                        "prompt_tokens": "200000",
                        "completion_tokens": "64000"
                      },
                      "supported_parameters": [
                        "max_tokens", "temperature", "tools", "structured_outputs", "reasoning", "include_reasoning"
                      ],
                      "default_parameters": {
                        "temperature": 1.0,
                        "top_p": null
                      },
                      "expiration_date": "2027-05-22"
                    },
                    {
                      "id": "deepseek/deepseek-r1",
                      "canonical_slug": "deepseek/deepseek-r1",
                      "hugging_face_id": "deepseek-ai/DeepSeek-R1",
                      "name": "DeepSeek: R1",
                      "created": 1737331200,
                      "description": "Reasoning model",
                      "context_length": 163840,
                      "architecture": {
                        "modality": "text->text",
                        "input_modalities": ["text"],
                        "output_modalities": ["text"],
                        "tokenizer": "DeepSeek",
                        "instruct_type": "deepseek-r1"
                      },
                      "pricing": {
                        "prompt": "0.00000055",
                        "completion": "0.00000219"
                      },
                      "top_provider": {
                        "context_length": 163840,
                        "max_completion_tokens": 32768,
                        "is_moderated": true
                      },
                      "per_request_limits": null,
                      "supported_parameters": ["temperature", "reasoning"],
                      "default_parameters": null,
                      "expiration_date": null
                    }
                  ]
                }""".trimIndent(),
            ).build(),
        )

        val provider = OpenRouterProvider(
            OpenRouterConfig(
                apiKey = "or-secret",
                baseUrl = server.url("/api/v1").toString(),
                appUrl = "https://example.com",
                appName = "Catalog Test",
            ),
        )
        val models = provider.use { PolyglotClient(listOf(it)).listModels(OpenRouterProvider.ID) }

        val recorded = server.takeRequest()
        assertEquals("GET", recorded.method)
        assertEquals("/api/v1/models", recorded.url.encodedPath)
        assertEquals("Bearer or-secret", recorded.headers["Authorization"])
        assertEquals("https://example.com", recorded.headers["HTTP-Referer"])
        assertEquals("Catalog Test", recorded.headers["X-Title"])

        assertEquals(2, models.size)
        val claude = models[0]
        assertEquals("anthropic/claude-sonnet-4", claude.id)
        assertEquals("anthropic/claude-4-sonnet-20250522", claude.canonicalSlug)
        assertNull(claude.huggingFaceId)
        assertEquals("Anthropic: Claude Sonnet 4", claude.name)
        assertEquals(1747930371L, claude.createdAt)
        assertEquals("Balanced intelligence and speed.", claude.description)
        assertEquals(200000, claude.contextLength)
        assertEquals(64000, claude.maxOutputTokens)
        assertEquals("2027-05-22", claude.expirationDate)

        val arch = assertNotNull(claude.architecture)
        assertEquals("text+image->text", arch.modality)
        assertEquals(setOf("file", "image", "text"), arch.inputModalities)
        assertEquals(setOf("text"), arch.outputModalities)
        assertEquals("Claude", arch.tokenizer)
        assertNull(arch.instructType)

        val pricing = assertNotNull(claude.pricing)
        assertEquals(0, BigDecimal("0.000003").compareTo(pricing.prompt))
        assertEquals(0, BigDecimal("3").compareTo(pricing.promptPerMillion))
        assertEquals(0, BigDecimal("0.000015").compareTo(pricing.completion))
        assertEquals(0, BigDecimal("15").compareTo(pricing.completionPerMillion))
        assertEquals(0, BigDecimal("0.0048").compareTo(pricing.image))
        assertEquals(0, BigDecimal("0").compareTo(pricing.request))
        assertEquals(0, BigDecimal("0.01").compareTo(pricing.webSearch))
        assertEquals(0, BigDecimal("0.000015").compareTo(pricing.internalReasoning))
        assertEquals(0, BigDecimal("0.0000003").compareTo(pricing.inputCacheRead))
        assertEquals(0, BigDecimal("0.00000375").compareTo(pricing.inputCacheWrite))

        val topProvider = assertNotNull(claude.topProvider)
        assertEquals(200000, topProvider.contextLength)
        assertEquals(64000, topProvider.maxCompletionTokens)
        assertEquals(false, topProvider.isModerated)

        assertEquals(setOf("max_tokens", "temperature", "tools", "structured_outputs", "reasoning", "include_reasoning"), claude.supportedParameters)
        assertEquals(JsonPrimitive(1.0), claude.defaultParameters["temperature"])
        assertEquals(JsonPrimitive("200000"), claude.perRequestLimits["prompt_tokens"])
        assertEquals(true, claude.supportsVision)
        assertEquals(true, claude.supportsDocuments)
        assertEquals(false, claude.supportsAudio)
        assertEquals(true, claude.supportsTools)
        assertEquals(true, claude.supportsStructuredOutput)
        assertEquals(true, claude.supportsReasoning)
        assertNotNull(claude.rawMetadata)

        val deepseek = models[1]
        assertEquals("deepseek-ai/DeepSeek-R1", deepseek.huggingFaceId)
        assertEquals("deepseek-r1", deepseek.architecture?.instructType)
        assertEquals(false, deepseek.supportsVision)
        assertEquals(false, deepseek.supportsTools)
        assertEquals(true, deepseek.supportsReasoning)
        assertEquals(true, deepseek.topProvider?.isModerated)
        assertTrue(deepseek.perRequestLimits.isEmpty())
        assertTrue(deepseek.defaultParameters.isEmpty())
        assertNull(deepseek.expirationDate)
    }

    @Test
    fun `supports embeddings, rotating tokens, AutoCloseable ownership, and redacts secrets`() = runTest {
        var calls = 0
        val externalClient = OkHttpClient()
        try {
            val provider = OpenRouterProvider(
                OpenRouterConfig(
                    tokenProvider = AccessTokenProvider { "token-${++calls}" },
                    baseUrl = server.url("/api/v1").toString(),
                    httpClient = externalClient,
                    extraHeaders = mapOf("X-Custom" to "secret-header-value"),
                ),
            )
            server.enqueue(
                MockResponse.Builder().code(200).body(
                    """{"data":[{"index":0,"embedding":[0.25,0.75]}],"usage":{"prompt_tokens":4,"total_tokens":4}}""",
                ).build(),
            )
            val embedded = provider.embed(EmbeddingRequest(ModelTarget(OpenRouterProvider.ID, "openai/text-embedding-3-small"), listOf("hello")))
            assertTrue(embedded.embeddings.single().contentEquals(floatArrayOf(0.25f, 0.75f)))
            assertEquals("Bearer token-1", server.takeRequest().headers["Authorization"])

            provider.close()
            assertFalse(externalClient.dispatcher.executorService.isShutdown)
        } finally {
            externalClient.dispatcher.executorService.shutdown()
            externalClient.connectionPool.evictAll()
        }

        val rendered = OpenRouterConfig(
            apiKey = "sk-or-v1-super-secret",
            extraHeaders = mapOf("X-Custom" to "hidden-value"),
        ).toString()
        assertFalse(rendered.contains("sk-or-v1-super-secret"))
        assertFalse(rendered.contains("hidden-value"))
        assertTrue(Capability.MODEL_CATALOG in OpenRouterProvider.CAPABILITIES)
        assertTrue(Capability.DOCUMENT_INPUT in OpenRouterProvider.CAPABILITIES)
        assertTrue(Capability.WEB_SEARCH in OpenRouterProvider.CAPABILITIES)
        assertTrue(Capability.REASONING in OpenRouterProvider.CAPABILITIES)
        assertTrue(Capability.EMBEDDINGS in OpenRouterProvider.CAPABILITIES)
    }
}
