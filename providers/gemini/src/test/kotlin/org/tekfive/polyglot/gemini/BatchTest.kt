package org.tekfive.polyglot.gemini

import com.google.auth.oauth2.AccessToken
import com.google.auth.oauth2.GoogleCredentials
import com.google.genai.Client
import com.google.genai.types.HttpOptions
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.tekfive.polyglot.BatchHandle
import org.tekfive.polyglot.BatchItem
import org.tekfive.polyglot.BatchState
import org.tekfive.polyglot.CachedContentHandle
import org.tekfive.polyglot.Capability
import org.tekfive.polyglot.ChatRequest
import org.tekfive.polyglot.ContentPart
import org.tekfive.polyglot.ContentSource
import org.tekfive.polyglot.FinishReason
import org.tekfive.polyglot.GenerationOptions
import org.tekfive.polyglot.InferenceSpeed
import org.tekfive.polyglot.Message
import org.tekfive.polyglot.MessageRole
import org.tekfive.polyglot.ModelTarget
import org.tekfive.polyglot.PolyglotClient
import org.tekfive.polyglot.PromptCaching
import org.tekfive.polyglot.ProviderErrorKind
import org.tekfive.polyglot.ProviderException
import org.tekfive.polyglot.ProviderId
import org.tekfive.polyglot.ReasoningEffort
import org.tekfive.polyglot.ResponseFormat
import org.tekfive.polyglot.ToolChoice
import org.tekfive.polyglot.ToolDefinition
import org.tekfive.polyglot.UnsupportedCapabilityException
import java.util.Base64
import java.util.Date
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BatchTest {
    private val server = MockWebServer()
    private lateinit var provider: GeminiProvider
    private lateinit var client: PolyglotClient
    private val model = "gemini-2.5-flash"
    private val target = ModelTarget(GeminiProvider.ID, model)

    @BeforeTest
    fun setUp() {
        server.start()
        provider = GeminiProvider(GeminiConfig(apiKey = "secret", baseUrl = server.url("/").toString()))
        client = PolyglotClient(listOf(provider))
    }

    @AfterTest
    fun tearDown() {
        provider.close()
        server.close()
    }

    private fun enqueueJson(body: String, code: Int = 200) {
        server.enqueue(
            MockResponse.Builder()
                .code(code)
                .setHeader("Content-Type", "application/json")
                .body(body)
                .build(),
        )
    }

    private fun newSdkClient(): Client {
        return Client.builder()
            .vertexAI(false)
            .apiKey("secret")
            .httpOptions(HttpOptions.builder().baseUrl(server.url("/").toString()).build())
            .build()
    }

    @Test
    fun `advertises BATCH capability and submits inlined batch preserving item IDs and request options`() = runTest {
        assertTrue(Capability.BATCH in provider.capabilities)

        enqueueJson(
            """
            {
              "name": "batches/inline-123",
              "metadata": {
                "model": "models/gemini-2.5-flash",
                "state": "BATCH_STATE_PENDING"
              }
            }
            """.trimIndent(),
        )

        val schema = buildJsonObject {
            put("type", "object")
            putJsonObject("properties") {
                putJsonObject("title") { put("type", "string") }
            }
        }
        val imageBase64 = Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3, 4))
        val lookupTool = ToolDefinition(
            name = "lookup",
            description = "Look up record",
            inputSchema = buildJsonObject { put("type", "object") },
        )

        val items = listOf(
            BatchItem(
                id = "req-schema",
                request = ChatRequest(
                    target = target,
                    messages = listOf(
                        Message.system("Be concise."),
                        Message(
                            MessageRole.USER,
                            listOf(
                                ContentPart.Text("Describe image as JSON."),
                                ContentPart.Image(ContentSource.Base64(imageBase64, "image/png")),
                            ),
                        ),
                    ),
                    options = GenerationOptions(
                        temperature = 0.25,
                        maxOutputTokens = 256,
                        reasoningEffort = ReasoningEffort.HIGH,
                        inferenceSpeed = InferenceSpeed.STANDARD,
                    ),
                    responseFormat = ResponseFormat.JsonSchema("summary", schema),
                ),
            ),
            BatchItem(
                id = "req-tools",
                request = ChatRequest(
                    target = target,
                    messages = listOf(Message.user("Find item 42")),
                    tools = listOf(lookupTool),
                    toolChoice = ToolChoice.Named("lookup"),
                ),
            ),
            BatchItem(
                id = "req-cache",
                request = ChatRequest(
                    target = target,
                    messages = listOf(Message.user("Question about cached doc")),
                    caching = PromptCaching(cachedContent = CachedContentHandle(target, "cachedContents/ctx-1")),
                ),
            ),
        )

        val handle = client.submitBatch(items)
        assertEquals(BatchHandle(GeminiProvider.ID, "batches/inline-123"), handle)

        val recorded = server.takeRequest()
        assertEquals("POST", recorded.method)
        assertEquals("/v1beta/models/gemini-2.5-flash:batchGenerateContent", recorded.url.encodedPath)

        val payload = Json.parseToJsonElement(recorded.body!!.utf8()).jsonObject
        val inlined = payload["batch"]!!.jsonObject["inputConfig"]!!.jsonObject["requests"]!!
            .jsonObject["requests"]!!.jsonArray
        assertEquals(3, inlined.size)

        val first = inlined[0].jsonObject
        assertEquals("req-schema", first["metadata"]!!.jsonObject["key"]!!.jsonPrimitive.content)
        val firstRequest = first["request"]!!.jsonObject
        assertEquals(
            "Be concise.",
            firstRequest["systemInstruction"]!!.jsonObject["parts"]!!.jsonArray[0]
                .jsonObject["text"]!!.jsonPrimitive.content,
        )
        val firstParts = firstRequest["contents"]!!.jsonArray[0].jsonObject["parts"]!!.jsonArray
        assertEquals("Describe image as JSON.", firstParts[0].jsonObject["text"]!!.jsonPrimitive.content)
        assertEquals("image/png", firstParts[1].jsonObject["inlineData"]!!.jsonObject["mimeType"]!!.jsonPrimitive.content)
        assertEquals(imageBase64, firstParts[1].jsonObject["inlineData"]!!.jsonObject["data"]!!.jsonPrimitive.content)
        val genConfig = firstRequest["generationConfig"]!!.jsonObject
        assertEquals("application/json", genConfig["responseMimeType"]!!.jsonPrimitive.content)
        assertEquals(schema, genConfig["responseJsonSchema"]!!.jsonObject)
        assertEquals(256, genConfig["maxOutputTokens"]!!.jsonPrimitive.content.toInt())
        assertEquals("HIGH", genConfig["thinkingConfig"]!!.jsonObject["thinkingLevel"]!!.jsonPrimitive.content)
        assertEquals("true", genConfig["thinkingConfig"]!!.jsonObject["includeThoughts"]!!.jsonPrimitive.content)
        assertNull(firstRequest["serviceTier"])

        val second = inlined[1].jsonObject
        assertEquals("req-tools", second["metadata"]!!.jsonObject["key"]!!.jsonPrimitive.content)
        val secondRequest = second["request"]!!.jsonObject
        assertEquals(
            "lookup",
            secondRequest["tools"]!!.jsonArray[0].jsonObject["functionDeclarations"]!!
                .jsonArray[0].jsonObject["name"]!!.jsonPrimitive.content,
        )
        assertEquals(
            "lookup",
            secondRequest["toolConfig"]!!.jsonObject["functionCallingConfig"]!!
                .jsonObject["allowedFunctionNames"]!!.jsonArray[0].jsonPrimitive.content,
        )

        val third = inlined[2].jsonObject
        assertEquals("req-cache", third["metadata"]!!.jsonObject["key"]!!.jsonPrimitive.content)
        assertEquals("cachedContents/ctx-1", third["request"]!!.jsonObject["cachedContent"]!!.jsonPrimitive.content)
    }

    @Test
    fun `switches to file-based JSONL upload when payload exceeds inline threshold`() = runTest {
        val uploadUrl = server.url("/upload/v1beta/files?upload_id=session-1").toString()
        server.enqueue(
            MockResponse.Builder()
                .code(200)
                .setHeader("X-Goog-Upload-URL", uploadUrl)
                .body("")
                .build(),
        )
        server.enqueue(
            MockResponse.Builder()
                .code(200)
                .setHeader("Content-Type", "application/json")
                .setHeader("X-Goog-Upload-Status", "final")
                .body("""{"file":{"name":"files/input-jsonl-1","mimeType":"application/jsonl"}}""")
                .build(),
        )
        enqueueJson("""{"name":"batches/file-456","metadata":{"state":"BATCH_STATE_PENDING"}}""")

        val schema = buildJsonObject {
            put("type", "object")
            putJsonObject("properties") {
                putJsonObject("answer") { put("type", "string") }
            }
        }
        val items = listOf(
            BatchItem(
                id = "large-1",
                request = ChatRequest(
                    target = target,
                    messages = listOf(Message.system("System rule"), Message.user("First prompt")),
                    options = GenerationOptions(temperature = 0.5, reasoningEffort = ReasoningEffort.MEDIUM),
                    responseFormat = ResponseFormat.JsonSchema("out", schema),
                ),
            ),
            BatchItem(
                id = "large-2",
                request = ChatRequest(
                    target = target,
                    messages = listOf(Message.user("Second prompt")),
                    responseFormat = ResponseFormat.Json,
                ),
            ),
        )

        GeminiProvider(newSdkClient(), vertexAi = false, batchInlineMaxBytes = 64).use { fileProvider ->
            val handle = fileProvider.submit(items)
            assertEquals(BatchHandle(GeminiProvider.ID, "batches/file-456"), handle)
        }

        val startReq = server.takeRequest()
        assertEquals("POST", startReq.method)
        assertEquals("resumable", startReq.headers["X-Goog-Upload-Protocol"])
        assertEquals("start", startReq.headers["X-Goog-Upload-Command"])
        assertEquals("application/jsonl", startReq.headers["X-Goog-Upload-Header-Content-Type"])

        val uploadReq = server.takeRequest()
        assertEquals("POST", uploadReq.method)
        assertEquals("upload, finalize", uploadReq.headers["X-Goog-Upload-Command"])
        val jsonlLines = uploadReq.body!!.utf8().lines().filter { it.isNotBlank() }
        assertEquals(2, jsonlLines.size)

        val line1 = Json.parseToJsonElement(jsonlLines[0]).jsonObject
        assertEquals("large-1", line1["key"]!!.jsonPrimitive.content)
        val line1Req = line1["request"]!!.jsonObject
        assertEquals(
            "System rule",
            line1Req["systemInstruction"]!!.jsonObject["parts"]!!.jsonArray[0]
                .jsonObject["text"]!!.jsonPrimitive.content,
        )
        assertEquals(schema, line1Req["generationConfig"]!!.jsonObject["responseJsonSchema"]!!.jsonObject)
        assertEquals("MEDIUM", line1Req["generationConfig"]!!.jsonObject["thinkingConfig"]!!.jsonObject["thinkingLevel"]!!.jsonPrimitive.content)

        val line2 = Json.parseToJsonElement(jsonlLines[1]).jsonObject
        assertEquals("large-2", line2["key"]!!.jsonPrimitive.content)
        assertEquals("application/json", line2["request"]!!.jsonObject["generationConfig"]!!.jsonObject["responseMimeType"]!!.jsonPrimitive.content)

        val createReq = server.takeRequest()
        assertEquals("POST", createReq.method)
        assertEquals("/v1beta/models/gemini-2.5-flash:batchGenerateContent", createReq.url.encodedPath)
        val createBody = Json.parseToJsonElement(createReq.body!!.utf8()).jsonObject
        assertEquals("files/input-jsonl-1", createBody["batch"]!!.jsonObject["inputConfig"]!!.jsonObject["fileName"]!!.jsonPrimitive.content)
    }

    @Test
    fun `rejects multi-model batches, fast serving speed, wrong provider handles, and Vertex AI before HTTP`() = runTest {
        assertFailsWith<IllegalArgumentException> {
            provider.submit(
                listOf(
                    BatchItem("a", ChatRequest(ModelTarget(GeminiProvider.ID, "gemini-2.5-flash"), listOf(Message.user("a")))),
                    BatchItem("b", ChatRequest(ModelTarget(GeminiProvider.ID, "gemini-2.5-pro"), listOf(Message.user("b")))),
                ),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            provider.submit(
                listOf(
                    BatchItem(
                        "fast",
                        ChatRequest(target, listOf(Message.user("hi")), options = GenerationOptions(inferenceSpeed = InferenceSpeed.FAST)),
                    ),
                ),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            provider.status(BatchHandle(ProviderId("openai"), "batches/123"))
        }
        assertFailsWith<IllegalArgumentException> {
            provider.status(BatchHandle(GeminiProvider.ID, "not-a-batch-name"))
        }

        val vertexSdk = Client.builder()
            .vertexAI(true)
            .project("test-project")
            .location("global")
            .credentials(GoogleCredentials.create(AccessToken("token", Date(System.currentTimeMillis() + 3600000))))
            .httpOptions(HttpOptions.builder().baseUrl(server.url("/").toString()).build())
            .build()
        GeminiProvider(vertexSdk, vertexAi = true).use { vertexProvider ->
            val err = assertFailsWith<UnsupportedCapabilityException> {
                vertexProvider.submit(listOf(BatchItem("1", ChatRequest(target, listOf(Message.user("hi"))))))
            }
            assertEquals(Capability.BATCH, err.capability)
        }
        assertEquals(0, server.requestCount)
    }

    @Test
    fun `maps all Gemini batch states, batchStats counts, and job metadata`() = runTest {
        val stateCases = listOf(
            "JOB_STATE_QUEUED" to BatchState.QUEUED,
            "JOB_STATE_PENDING" to BatchState.QUEUED,
            "BATCH_STATE_PENDING" to BatchState.QUEUED,
            "JOB_STATE_RUNNING" to BatchState.RUNNING,
            "JOB_STATE_UPDATING" to BatchState.RUNNING,
            "BATCH_STATE_RUNNING" to BatchState.RUNNING,
            "JOB_STATE_SUCCEEDED" to BatchState.COMPLETED,
            "JOB_STATE_PARTIALLY_SUCCEEDED" to BatchState.COMPLETED,
            "BATCH_STATE_SUCCEEDED" to BatchState.COMPLETED,
            "JOB_STATE_FAILED" to BatchState.FAILED,
            "BATCH_STATE_FAILED" to BatchState.FAILED,
            "JOB_STATE_CANCELLING" to BatchState.CANCELLED,
            "JOB_STATE_CANCELLED" to BatchState.CANCELLED,
            "BATCH_STATE_CANCELLED" to BatchState.CANCELLED,
            "JOB_STATE_EXPIRED" to BatchState.EXPIRED,
            "BATCH_STATE_EXPIRED" to BatchState.EXPIRED,
        )

        val handle = BatchHandle(GeminiProvider.ID, "batches/status-job")
        for ((wireState, expectedState) in stateCases) {
            enqueueJson(
                """
                {
                  "name": "batches/status-job",
                  "metadata": {
                    "state": "$wireState",
                    "model": "models/gemini-2.5-flash",
                    "createTime": "2026-06-01T10:00:00Z",
                    "endTime": "2026-06-01T10:15:00Z",
                    "inputConfig": { "fileName": "files/in-1" },
                    "output": { "responsesFile": "files/out-1" },
                    "batchStats": {
                      "requestCount": "10",
                      "successfulRequestCount": "7",
                      "failedRequestCount": "1",
                      "pendingRequestCount": "2"
                    }
                  }
                }
                """.trimIndent(),
            )

            val status = client.batchStatus(handle)
            assertEquals(handle, status.handle)
            assertEquals(expectedState, status.state, "Failed for wire state $wireState")
            assertEquals(
                mapOf(
                    "requestCount" to 10L,
                    "successfulRequestCount" to 7L,
                    "failedRequestCount" to 1L,
                    "pendingRequestCount" to 2L,
                ),
                status.counts,
            )
            assertEquals(
                mapOf(
                    "providerState" to wireState,
                    "model" to "models/gemini-2.5-flash",
                    "srcFileName" to "files/in-1",
                    "destFileName" to "files/out-1",
                    "createTime" to "2026-06-01T10:00:00Z",
                    "endTime" to "2026-06-01T10:15:00Z",
                ),
                status.metadata,
            )

            val req = server.takeRequest()
            assertEquals("GET", req.method)
            assertEquals("/v1beta/batches/status-job", req.url.encodedPath)
        }
    }

    @Test
    fun `downloads JSONL results across restart with structured output, reasoning, tool calls, usage, and per-item errors`() = runTest {
        val signature = Base64.getEncoder().encodeToString("batch-thought-sig".toByteArray())
        enqueueJson(
            """
            {
              "name": "batches/file-results",
              "done": true,
              "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "model": "models/gemini-2.5-flash",
                "output": {
                  "responsesFile": "files/batch-out-99"
                }
              }
            }
            """.trimIndent(),
        )

        val jsonl = listOf(
            """{"key":"structured-1","response":{"responseId":"resp-1","candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"Thinking through schema.","thought":true},{"text":"{\"title\":\"Policy\"}"}]}}],"usageMetadata":{"promptTokenCount":120,"cachedContentTokenCount":80,"candidatesTokenCount":15,"thoughtsTokenCount":25}}}""",
            """{"key":"tool-2","response":{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"functionCall":{"id":"call-9","name":"lookup","args":{"id":42}},"thoughtSignature":"$signature"}]}}]}}""",
            """{"key":"err-rate","error":{"code":8,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded"}}""",
            """{"key":"err-invalid","error":{"code":400,"status":"INVALID_ARGUMENT","message":"Bad schema"}}""",
        ).joinToString("\n")
        server.enqueue(
            MockResponse.Builder()
                .code(200)
                .setHeader("Content-Type", "application/jsonl")
                .body(jsonl)
                .build(),
        )

        // Fresh provider instance simulates process restart with only BatchHandle persisted.
        val results = GeminiProvider(GeminiConfig(apiKey = "secret", baseUrl = server.url("/").toString())).use { restarted ->
            restarted.results(BatchHandle(GeminiProvider.ID, "batches/file-results"))
        }

        assertEquals(4, results.size)

        val first = results[0]
        assertEquals("structured-1", first.id)
        assertNull(first.error)
        val firstResp = assertNotNull(first.response)
        assertEquals(target, firstResp.target)
        assertEquals("""{"title":"Policy"}""", firstResp.text)
        assertEquals("Policy", firstResp.structuredOutput?.jsonObject?.get("title")?.jsonPrimitive?.content)
        assertEquals("Thinking through schema.", firstResp.reasoning)
        assertEquals(120L, firstResp.usage.inputTokens)
        assertEquals(15L, firstResp.usage.outputTokens)
        assertEquals(25L, firstResp.usage.reasoningTokens)
        assertEquals(80L, firstResp.usage.cacheReadInputTokens)
        assertEquals(FinishReason.STOP, firstResp.finishReason)
        assertEquals("resp-1", firstResp.providerMetadata["requestId"])

        val second = results[1]
        assertEquals("tool-2", second.id)
        assertNull(second.error)
        val secondResp = assertNotNull(second.response)
        assertEquals(1, secondResp.toolCalls.size)
        assertEquals(
            ContentPart.ToolCall(
                id = "call-9",
                name = "lookup",
                arguments = buildJsonObject { put("id", 42) },
                thoughtSignature = signature,
            ),
            secondResp.toolCalls[0],
        )

        val third = results[2]
        assertEquals("err-rate", third.id)
        assertNull(third.response)
        val thirdErr = assertNotNull(third.error)
        assertEquals(GeminiProvider.ID, thirdErr.provider)
        assertEquals(ProviderErrorKind.RATE_LIMIT, thirdErr.kind)
        assertTrue(thirdErr.retryable)
        assertEquals("Quota exceeded", thirdErr.message)
        assertEquals(8, thirdErr.statusCode)

        val fourth = results[3]
        assertEquals("err-invalid", fourth.id)
        assertNull(fourth.response)
        val fourthErr = assertNotNull(fourth.error)
        assertEquals(ProviderErrorKind.INVALID_REQUEST, fourthErr.kind)
        assertFalse(fourthErr.retryable)
        assertEquals("Bad schema", fourthErr.message)
        assertEquals(400, fourthErr.statusCode)

        val getJobReq = server.takeRequest()
        assertEquals("GET", getJobReq.method)
        assertEquals("/v1beta/batches/file-results", getJobReq.url.encodedPath)
        val downloadReq = server.takeRequest()
        assertEquals("GET", downloadReq.method)
        assertEquals("/v1beta/files/batch-out-99:download", downloadReq.url.encodedPath)
        assertEquals("media", downloadReq.url.queryParameter("alt"))
    }

    @Test
    fun `reads inlinedResponses fallback across restart with item metadata keys and per-item errors`() = runTest {
        enqueueJson(
            """
            {
              "name": "batches/inline-results",
              "done": true,
              "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "model": "models/gemini-2.5-flash",
                "output": {
                  "inlinedResponses": {
                    "inlinedResponses": [
                      {
                        "metadata": { "key": "inline-ok" },
                        "response": {
                          "candidates": [
                            {
                              "finishReason": "MAX_TOKENS",
                              "content": { "role": "model", "parts": [{ "text": "Plain text answer" }] }
                            }
                          ],
                          "usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 5 }
                        }
                      },
                      {
                        "metadata": { "key": "inline-err" },
                        "error": {
                          "code": 4,
                          "status": "DEADLINE_EXCEEDED",
                          "message": "Item timed out"
                        }
                      }
                    ]
                  }
                }
              }
            }
            """.trimIndent(),
        )

        val results = GeminiProvider(GeminiConfig(apiKey = "secret", baseUrl = server.url("/").toString())).use { restarted ->
            restarted.results(BatchHandle(GeminiProvider.ID, "batches/inline-results"))
        }

        assertEquals(2, results.size)

        val ok = results[0]
        assertEquals("inline-ok", ok.id)
        assertNull(ok.error)
        val okResp = assertNotNull(ok.response)
        assertEquals(target, okResp.target)
        assertEquals("Plain text answer", okResp.text)
        assertNull(okResp.structuredOutput)
        assertEquals(FinishReason.MAX_TOKENS, okResp.finishReason)
        assertEquals(10L, okResp.usage.inputTokens)
        assertEquals(5L, okResp.usage.outputTokens)

        val failed = results[1]
        assertEquals("inline-err", failed.id)
        assertNull(failed.response)
        val err = assertNotNull(failed.error)
        assertEquals(ProviderErrorKind.TIMEOUT, err.kind)
        assertTrue(err.retryable)
        assertEquals("Item timed out", err.message)
        assertEquals(4, err.statusCode)
    }

    @Test
    fun `cancels batch and returns refreshed BatchStatus`() = runTest {
        enqueueJson("{}")
        enqueueJson(
            """
            {
              "name": "batches/cancel-me",
              "metadata": {
                "state": "BATCH_STATE_CANCELLED",
                "model": "models/gemini-2.5-flash"
              }
            }
            """.trimIndent(),
        )

        val handle = BatchHandle(GeminiProvider.ID, "batches/cancel-me")
        val status = client.cancelBatch(handle)

        assertEquals(handle, status.handle)
        assertEquals(BatchState.CANCELLED, status.state)
        assertEquals("BATCH_STATE_CANCELLED", status.metadata["providerState"])

        val cancelReq = server.takeRequest()
        assertEquals("POST", cancelReq.method)
        assertEquals("/v1beta/batches/cancel-me:cancel", cancelReq.url.encodedPath)
        val getReq = server.takeRequest()
        assertEquals("GET", getReq.method)
        assertEquals("/v1beta/batches/cancel-me", getReq.url.encodedPath)
    }

    @Test
    fun `deletes batch job and associated input and output files, treating 404 as idempotent`() = runTest {
        val handle = BatchHandle(GeminiProvider.ID, "batches/del-1")
        enqueueJson(
            """
            {
              "name": "batches/del-1",
              "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "inputConfig": { "fileName": "files/in-1" },
                "output": { "responsesFile": "files/out-1" }
              }
            }
            """.trimIndent(),
        )
        enqueueJson("{}")
        enqueueJson("{}")
        enqueueJson("{}")

        client.deleteBatch(handle)

        val req1 = server.takeRequest()
        assertEquals("GET", req1.method)
        assertEquals("/v1beta/batches/del-1", req1.url.encodedPath)
        val req2 = server.takeRequest()
        assertEquals("DELETE", req2.method)
        assertEquals("/v1beta/files/in-1", req2.url.encodedPath)
        val req3 = server.takeRequest()
        assertEquals("DELETE", req3.method)
        assertEquals("/v1beta/files/out-1", req3.url.encodedPath)
        val req4 = server.takeRequest()
        assertEquals("DELETE", req4.method)
        assertEquals("/v1beta/batches/del-1", req4.url.encodedPath)

        // Already-deleted batch (404 on GET and 404 on DELETE) is a no-op.
        enqueueJson("""{"error":{"code":404,"message":"Not found","status":"NOT_FOUND"}}""", code = 404)
        enqueueJson("""{"error":{"code":404,"message":"Not found","status":"NOT_FOUND"}}""", code = 404)
        client.deleteBatch(handle)
        assertEquals("GET", server.takeRequest().method)
        assertEquals("DELETE", server.takeRequest().method)

        // Already-deleted files (404 on file DELETE) still delete the batch job cleanly.
        enqueueJson(
            """
            {
              "name": "batches/del-1",
              "metadata": {
                "state": "BATCH_STATE_SUCCEEDED",
                "inputConfig": { "fileName": "files/in-gone" },
                "output": { "responsesFile": "files/out-gone" }
              }
            }
            """.trimIndent(),
        )
        enqueueJson("""{"error":{"code":404,"message":"File gone","status":"NOT_FOUND"}}""", code = 404)
        enqueueJson("""{"error":{"code":404,"message":"File gone","status":"NOT_FOUND"}}""", code = 404)
        enqueueJson("""{"error":{"code":404,"message":"Job gone","status":"NOT_FOUND"}}""", code = 404)
        client.deleteBatch(handle)
        assertEquals(4, (1..4).map { server.takeRequest() }.size)

        // Non-404 errors propagate as ProviderException.
        enqueueJson("""{"error":{"code":403,"message":"Permission denied","status":"PERMISSION_DENIED"}}""", code = 403)
        val error = assertFailsWith<ProviderException> { client.deleteBatch(handle) }
        assertEquals(ProviderErrorKind.PERMISSION, error.kind)
    }
}
