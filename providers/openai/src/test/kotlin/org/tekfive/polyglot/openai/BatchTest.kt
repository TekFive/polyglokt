package org.tekfive.polyglot.openai

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchProvider
import org.tekfive.polyglot.BatchState
import org.tekfive.polyglot.PromptCaching
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.FinishReason
import org.tekfive.polyglot.GenerationOptions
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ReasoningEffort
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.ToolChoice
import org.tekfive.polyglot.ToolDefinition
import org.tekfive.polyglot.Usage
import org.tekfive.polyglot.WebSearchOptions
import org.tekfive.polyglot.WebSource
import java.time.Duration
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BatchTest {
    private val target = ModelTarget(OpenAiProvider.ID, "gpt-4.1")
    private val schema = buildJsonObject {
        put("type", "object")
        put("properties", buildJsonObject {
            put("answer", buildJsonObject { put("type", "string") })
        })
        put("required", Json.parseToJsonElement("""["answer"]"""))
        put("additionalProperties", false)
    }

    private fun jsonResponse(body: String, code: Int = 200) = MockResponse.Builder()
        .code(code)
        .setHeader("Content-Type", "application/json")
        .body(body)
        .build()

    private fun batchJson(
        id: String = "batch_123",
        status: String = "completed",
        endpoint: String = "/v1/chat/completions",
        inputFileId: String = "file_in_1",
        outputFileId: String? = "file_out_1",
        errorFileId: String? = "file_err_1",
        total: Long = 3,
        completed: Long = 2,
        failed: Long = 1,
    ): String {
        val outputField = outputFileId?.let { ""","output_file_id":"$it"""" } ?: ""
        val errorField = errorFileId?.let { ""","error_file_id":"$it"""" } ?: ""
        return """{"id":"$id","object":"batch","endpoint":"$endpoint","input_file_id":"$inputFileId","completion_window":"24h","status":"$status","created_at":1700000000$outputField$errorField,"request_counts":{"total":$total,"completed":$completed,"failed":$failed}}"""
    }

    @Test
    fun `advertises BATCH capability and implements BatchProvider`() {
        assertTrue(Capability.BATCH in OpenAiProvider.CAPABILITIES)
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                assertIs<BatchProvider>(provider)
                assertTrue(Capability.BATCH in provider.capabilities)
            }
        }
    }

    @Test
    fun `chat completions batch lifecycle submit status results cancel delete`() = runTest {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                // 1. Submit: upload file + create batch
                server.enqueue(jsonResponse("""{"id":"file_in_1","object":"file","bytes":256,"created_at":1700000000,"filename":"batch.jsonl","purpose":"batch"}"""))
                server.enqueue(jsonResponse(batchJson(status = "validating", outputFileId = null, errorFileId = null, total = 2, completed = 0, failed = 0)))

                val items = listOf(
                    BatchItem(
                        id = "req-1",
                        request = ChatRequest(
                            target = target,
                            messages = listOf(Message.system("Be concise"), Message.user("Say hi")),
                            options = GenerationOptions(
                                temperature = 0.2,
                                maxOutputTokens = 64,
                                reasoningEffort = ReasoningEffort.MEDIUM,
                            ),
                            caching = PromptCaching(key = "batch-cache", ttl = Duration.ofMinutes(30)),
                        ),
                    ),
                    BatchItem(
                        id = "req-2",
                        request = ChatRequest(
                            target = target,
                            messages = listOf(Message.user("Return JSON")),
                            tools = listOf(ToolDefinition("lookup", "Lookup item", schema)),
                            toolChoice = ToolChoice.Auto,
                            responseFormat = ResponseFormat.JsonSchema("answer", schema),
                        ),
                    ),
                )

                val handle = provider.submit(items)
                assertEquals(BatchHandle(OpenAiProvider.ID, "batch_123"), handle)

                val uploadRequest = server.takeRequest()
                assertEquals("POST", uploadRequest.method)
                assertEquals("/v1/files", uploadRequest.url.encodedPath)
                val multipartBody = uploadRequest.body!!.utf8()
                assertTrue(multipartBody.contains("filename=\"batch.jsonl\""), "Expected batch.jsonl filename in multipart upload")
                assertTrue(multipartBody.contains("name=\"purpose\""))
                assertTrue(multipartBody.contains("batch"))

                val jsonlLines = multipartBody.lines().filter { it.trimStart().startsWith("{\"custom_id\":") }
                assertEquals(2, jsonlLines.size)
                val line1 = Json.parseToJsonElement(jsonlLines[0]).jsonObject
                assertEquals("req-1", line1["custom_id"]?.jsonPrimitive?.content)
                assertEquals("POST", line1["method"]?.jsonPrimitive?.content)
                assertEquals("/v1/chat/completions", line1["url"]?.jsonPrimitive?.content)
                val body1 = line1.getValue("body").jsonObject
                assertEquals("gpt-4.1", body1["model"]?.jsonPrimitive?.content)
                assertEquals(64, body1["max_completion_tokens"]?.jsonPrimitive?.int)
                assertEquals("medium", body1["reasoning_effort"]?.jsonPrimitive?.content)
                assertEquals("batch-cache", body1["prompt_cache_key"]?.jsonPrimitive?.content)

                val line2 = Json.parseToJsonElement(jsonlLines[1]).jsonObject
                assertEquals("req-2", line2["custom_id"]?.jsonPrimitive?.content)
                val body2 = line2.getValue("body").jsonObject
                assertEquals("json_schema", body2.getValue("response_format").jsonObject["type"]?.jsonPrimitive?.content)
                assertEquals("lookup", body2.getValue("tools").jsonArray[0].jsonObject.getValue("function").jsonObject["name"]?.jsonPrimitive?.content)

                val batchCreateRequest = server.takeRequest()
                assertEquals("POST", batchCreateRequest.method)
                assertEquals("/v1/batches", batchCreateRequest.url.encodedPath)
                val batchCreateBody = Json.parseToJsonElement(batchCreateRequest.body!!.utf8()).jsonObject
                assertEquals("file_in_1", batchCreateBody["input_file_id"]?.jsonPrimitive?.content)
                assertEquals("/v1/chat/completions", batchCreateBody["endpoint"]?.jsonPrimitive?.content)
                assertEquals("24h", batchCreateBody["completion_window"]?.jsonPrimitive?.content)

                // 2. Status mapping across all OpenAI states
                val stateCases = listOf(
                    "validating" to BatchState.QUEUED,
                    "in_progress" to BatchState.RUNNING,
                    "finalizing" to BatchState.RUNNING,
                    "completed" to BatchState.COMPLETED,
                    "failed" to BatchState.FAILED,
                    "expired" to BatchState.EXPIRED,
                    "cancelling" to BatchState.CANCELLED,
                    "cancelled" to BatchState.CANCELLED,
                )
                for ((providerStatus, expectedState) in stateCases) {
                    server.enqueue(jsonResponse(batchJson(status = providerStatus)))
                    val status = provider.status(handle)
                    assertEquals(handle, status.handle)
                    assertEquals(expectedState, status.state)
                    assertEquals(mapOf("total" to 3L, "completed" to 2L, "failed" to 1L), status.counts)
                    assertEquals("/v1/chat/completions", status.metadata["endpoint"])
                    assertEquals("file_in_1", status.metadata["inputFileId"])
                    assertEquals("file_out_1", status.metadata["outputFileId"])
                    assertEquals("file_err_1", status.metadata["errorFileId"])
                    assertEquals(providerStatus, status.metadata["providerStatus"])
                    val statusRequest = server.takeRequest()
                    assertEquals("GET", statusRequest.method)
                    assertEquals("/v1/batches/batch_123", statusRequest.url.encodedPath)
                }

                // 3. Results: output file (success text + JSON + tool call + inline HTTP error) + error file (new error + duplicate)
                val outputJsonl = listOf(
                    """{"id":"batch_req_1","custom_id":"req-1","response":{"status_code":200,"request_id":"req_hdr_1","body":{"id":"chatcmpl-1","object":"chat.completion","created":1700000001,"model":"gpt-4.1","service_tier":"default","choices":[{"index":0,"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":2}}}},"error":null}""",
                    """{"id":"batch_req_2","custom_id":"req-2","response":{"status_code":200,"request_id":"req_hdr_2","body":{"id":"chatcmpl-2","object":"chat.completion","created":1700000002,"model":"gpt-4.1","choices":[{"index":0,"message":{"role":"assistant","content":"{\"answer\":\"yes\"}","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"answer\":\"ok\"}"}}]},"finish_reason":"tool_calls"}]}},"error":null}""",
                    """{"id":"batch_req_3","custom_id":"req-3","response":{"status_code":429,"request_id":"req_hdr_3","body":{"error":{"message":"Rate limit reached","type":"rate_limit_error","code":"rate_limit_exceeded"}}},"error":null}""",
                ).joinToString("\n")
                val errorJsonl = listOf(
                    // Duplicate of req-3 should be ignored since already present in output file.
                    """{"id":"batch_req_3","custom_id":"req-3","response":null,"error":{"code":"rate_limit_exceeded","message":"Duplicate error"}}""",
                    """{"id":"batch_req_4","custom_id":"req-4","response":null,"error":{"code":"batch_expired","message":"Request expired"}}""",
                ).joinToString("\n")

                server.enqueue(jsonResponse(batchJson(status = "completed")))
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "application/jsonl").body(outputJsonl).build())
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "application/jsonl").body(errorJsonl).build())

                val results = provider.results(handle)
                assertEquals(listOf("req-1", "req-2", "req-3", "req-4"), results.map { it.id })

                val r1 = results[0]
                assertNull(r1.error)
                val resp1 = assertNotNull(r1.response)
                assertEquals(ModelTarget(OpenAiProvider.ID, "gpt-4.1"), resp1.target)
                assertEquals("Hello!", resp1.text)
                assertNull(resp1.structuredOutput)
                assertEquals(FinishReason.STOP, resp1.finishReason)
                assertEquals(Usage(12, 5, reasoningTokens = 2, cacheReadInputTokens = 4), resp1.usage)
                assertEquals("chatcmpl-1", resp1.providerMetadata["requestId"])
                assertEquals("default", resp1.providerMetadata["serviceTier"])

                val r2 = results[1]
                assertNull(r2.error)
                val resp2 = assertNotNull(r2.response)
                assertEquals("""{"answer":"yes"}""", resp2.text)
                assertEquals(buildJsonObject { put("answer", "yes") }, resp2.structuredOutput)
                assertEquals(FinishReason.TOOL_CALLS, resp2.finishReason)
                assertEquals(listOf(ContentPart.ToolCall("call_1", "lookup", buildJsonObject { put("answer", "ok") })), resp2.toolCalls)

                val r3 = results[2]
                assertNull(r3.response)
                val err3 = assertNotNull(r3.error)
                assertEquals(ProviderErrorKind.RATE_LIMIT, err3.kind)
                assertEquals(429, err3.statusCode)
                assertEquals("req_hdr_3", err3.requestId)
                assertEquals("Rate limit reached", err3.message)

                val r4 = results[3]
                assertNull(r4.response)
                val err4 = assertNotNull(r4.error)
                assertEquals(ProviderErrorKind.TIMEOUT, err4.kind)
                assertEquals("Request expired", err4.message)

                assertEquals("/v1/batches/batch_123", server.takeRequest().url.encodedPath)
                assertEquals("/v1/files/file_out_1/content", server.takeRequest().url.encodedPath)
                assertEquals("/v1/files/file_err_1/content", server.takeRequest().url.encodedPath)

                // 4. Cancel
                server.enqueue(jsonResponse(batchJson(status = "cancelling")))
                val cancelled = provider.cancel(handle)
                assertEquals(BatchState.CANCELLED, cancelled.state)
                assertEquals("cancelling", cancelled.metadata["providerStatus"])
                val cancelRequest = server.takeRequest()
                assertEquals("POST", cancelRequest.method)
                assertEquals("/v1/batches/batch_123/cancel", cancelRequest.url.encodedPath)

                // 5. Delete cleans up input, output, error files (ignoring 404 on already-deleted file)
                server.enqueue(jsonResponse(batchJson(status = "completed")))
                server.enqueue(jsonResponse("""{"id":"file_in_1","object":"file","deleted":true}"""))
                server.enqueue(jsonResponse("""{"error":{"message":"No such file","type":"invalid_request_error"}}""", code = 404))
                server.enqueue(jsonResponse("""{"id":"file_err_1","object":"file","deleted":true}"""))
                provider.delete(handle)

                assertEquals("/v1/batches/batch_123", server.takeRequest().url.encodedPath)
                val del1 = server.takeRequest()
                assertEquals("DELETE", del1.method)
                assertEquals("/v1/files/file_in_1", del1.url.encodedPath)
                val del2 = server.takeRequest()
                assertEquals("DELETE", del2.method)
                assertEquals("/v1/files/file_out_1", del2.url.encodedPath)
                val del3 = server.takeRequest()
                assertEquals("DELETE", del3.method)
                assertEquals("/v1/files/file_err_1", del3.url.encodedPath)

                // 6. Delete is idempotent when batch itself returns 404
                server.enqueue(jsonResponse("""{"error":{"message":"Not found","type":"invalid_request_error"}}""", code = 404))
                provider.delete(handle)
                assertEquals("/v1/batches/batch_123", server.takeRequest().url.encodedPath)
            }
        }
    }

    @Test
    fun `responses api batch end to end`() = runTest {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                server.enqueue(jsonResponse("""{"id":"file_resp_in","object":"file","bytes":300,"created_at":1700000000,"filename":"batch.jsonl","purpose":"batch"}"""))
                server.enqueue(jsonResponse(batchJson(id = "batch_resp_1", status = "validating", endpoint = "/v1/responses", inputFileId = "file_resp_in", outputFileId = null, errorFileId = null, total = 1, completed = 0, failed = 0)))

                val responsesRequest = ChatRequest(
                    target = target,
                    messages = listOf(Message.system("Return JSON"), Message.user("Search news")),
                    options = GenerationOptions(
                        temperature = 0.2,
                        maxOutputTokens = 128,
                        reasoningEffort = ReasoningEffort.HIGH,
                    ),
                    responseFormat = ResponseFormat.JsonSchema("answer", schema),
                    webSearch = WebSearchOptions(maxUses = 2, allowedDomains = listOf("news.test")),
                )

                val handle = provider.submit(listOf(BatchItem("resp-1", responsesRequest)))
                assertEquals(BatchHandle(OpenAiProvider.ID, "batch_resp_1"), handle)

                val uploadBody = server.takeRequest().body!!.utf8()
                val line = Json.parseToJsonElement(uploadBody.lines().first { it.trimStart().startsWith("{\"custom_id\":") }).jsonObject
                assertEquals("resp-1", line["custom_id"]?.jsonPrimitive?.content)
                assertEquals("/v1/responses", line["url"]?.jsonPrimitive?.content)
                val body = line.getValue("body").jsonObject
                assertEquals("gpt-4.1", body["model"]?.jsonPrimitive?.content)
                assertEquals("high", body.getValue("reasoning").jsonObject["effort"]?.jsonPrimitive?.content)
                assertEquals("json_schema", body.getValue("text").jsonObject.getValue("format").jsonObject["type"]?.jsonPrimitive?.content)
                assertEquals("web_search", body.getValue("tools").jsonArray[0].jsonObject["type"]?.jsonPrimitive?.content)

                val createBody = Json.parseToJsonElement(server.takeRequest().body!!.utf8()).jsonObject
                assertEquals("/v1/responses", createBody["endpoint"]?.jsonPrimitive?.content)

                val responseBody = """{"id":"resp_abc","status":"completed","object":"response","model":"gpt-4.1","service_tier":"default","output":[{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"news","sources":[{"type":"url","url":"https://news.test/1"}]}},{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"checked news"}]},{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{\"answer\":\"sunny\"}","annotations":[{"type":"url_citation","url":"https://news.test/1","title":"News","start_index":0,"end_index":5}]}]}],"usage":{"input_tokens":20,"input_tokens_details":{"cached_tokens":5},"output_tokens":8,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":28}}"""
                val outputJsonl = """{"id":"batch_req_resp","custom_id":"resp-1","response":{"status_code":200,"request_id":"req_resp_1","body":$responseBody},"error":null}"""

                server.enqueue(jsonResponse(batchJson(id = "batch_resp_1", status = "completed", endpoint = "/v1/responses", inputFileId = "file_resp_in", outputFileId = "file_resp_out", errorFileId = null, total = 1, completed = 1, failed = 0)))
                server.enqueue(MockResponse.Builder().setHeader("Content-Type", "application/jsonl").body(outputJsonl).build())

                val results = provider.results(handle)
                assertEquals(1, results.size)
                val item = results.single()
                assertEquals("resp-1", item.id)
                assertNull(item.error)
                val chat = assertNotNull(item.response)
                assertEquals(ModelTarget(OpenAiProvider.ID, "gpt-4.1"), chat.target)
                assertEquals("""{"answer":"sunny"}""", chat.text)
                assertEquals(buildJsonObject { put("answer", "sunny") }, chat.structuredOutput)
                assertEquals("checked news", chat.reasoning)
                assertEquals(FinishReason.STOP, chat.finishReason)
                assertEquals(Usage(20, 8, reasoningTokens = 3, cacheReadInputTokens = 5), chat.usage)
                assertEquals(listOf(WebSource("https://news.test/1", "News")), chat.webSources)
                assertEquals("resp_abc", chat.providerMetadata["requestId"])
                assertEquals("default", chat.providerMetadata["serviceTier"])
            }
        }
    }

    @Test
    fun `rejects mixed chat completions and responses items and invalid inputs before HTTP`() = runTest {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                val chatItem = BatchItem("chat-1", ChatRequest(target, listOf(Message.user("hi"))))
                val responsesItem = BatchItem(
                    "resp-1",
                    ChatRequest(target, listOf(Message.user("search")), webSearch = WebSearchOptions()),
                )

                assertFailsWith<IllegalArgumentException> {
                    provider.submit(listOf(chatItem, responsesItem))
                }
                assertFailsWith<IllegalArgumentException> {
                    provider.submit(emptyList())
                }
                assertFailsWith<IllegalArgumentException> {
                    provider.submit(listOf(chatItem, chatItem))
                }
                assertFailsWith<IllegalArgumentException> {
                    provider.submit(
                        listOf(
                            BatchItem(
                                "fast-1",
                                ChatRequest(target, listOf(Message.user("hi")), options = GenerationOptions(inferenceSpeed = InferenceSpeed.FAST)),
                            ),
                        ),
                    )
                }
                val wrongHandle = BatchHandle(ProviderId("anthropic"), "msgbatch_1")
                assertFailsWith<IllegalArgumentException> { provider.status(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.results(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.cancel(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.delete(wrongHandle) }

                assertEquals(0, server.requestCount)
            }
        }
    }

    @Test
    fun `maps SDK errors on batch calls to ProviderException`() = runTest {
        MockWebServer().use { server ->
            server.start()
            OpenAiProvider(OpenAiConfig("secret", server.url("/v1").toString(), maxRetries = 0)).use { provider ->
                server.enqueue(jsonResponse("""{"error":{"message":"Too many requests","type":"rate_limit_error"}}""", code = 429))
                val error = assertFailsWith<ProviderException> {
                    provider.status(BatchHandle(OpenAiProvider.ID, "batch_429"))
                }
                assertEquals(OpenAiProvider.ID, error.provider)
                assertEquals(ProviderErrorKind.RATE_LIMIT, error.kind)
                assertEquals(429, error.statusCode)
            }
        }
    }
}
