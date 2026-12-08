package org.tekfive.polyglot.anthropic

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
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
import org.tekfive.polyglot.UnsupportedCapabilityException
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
    private val target = ModelTarget(AnthropicProvider.ID, "claude-sonnet-4-6")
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
        id: String = "msgbatch_123",
        processingStatus: String = "in_progress",
        processing: Long = 2,
        succeeded: Long = 0,
        errored: Long = 0,
        canceled: Long = 0,
        expired: Long = 0,
        resultsUrl: String? = null,
        endedAt: String? = null,
    ): String {
        val resultsField = resultsUrl?.let { "\"$it\"" } ?: "null"
        val endedField = endedAt?.let { "\"$it\"" } ?: "null"
        return """{"id":"$id","type":"message_batch","processing_status":"$processingStatus","request_counts":{"processing":$processing,"succeeded":$succeeded,"errored":$errored,"canceled":$canceled,"expired":$expired},"ended_at":$endedField,"created_at":"2026-12-08T00:00:00Z","expires_at":"2026-12-09T00:00:00Z","cancel_initiated_at":null,"archived_at":null,"results_url":$resultsField}"""
    }

    @Test
    fun `advertises BATCH capability and implements BatchProvider`() {
        assertTrue(Capability.BATCH in AnthropicProvider.CAPABILITIES)
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                assertIs<BatchProvider>(provider)
                assertTrue(Capability.BATCH in provider.capabilities)
            }
        }
    }

    @Test
    fun `submit preserves system structured output reasoning caching tools and web search`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                server.enqueue(jsonResponse(batchJson(id = "msgbatch_001", processingStatus = "in_progress")))

                val items = listOf(
                    BatchItem(
                        id = "item_1-ok",
                        request = ChatRequest(
                            target = target,
                            messages = listOf(
                                Message.system("You are helpful"),
                                Message.user("Answer in JSON"),
                            ),
                            options = GenerationOptions(
                                maxOutputTokens = 256,
                                temperature = 0.2,
                                reasoningEffort = ReasoningEffort.HIGH,
                            ),
                            responseFormat = ResponseFormat.JsonSchema("answer", schema),
                            caching = PromptCaching(ttl = Duration.ofHours(1)),
                        ),
                    ),
                    BatchItem(
                        id = "a".repeat(64),
                        request = ChatRequest(
                            target = target,
                            messages = listOf(
                                Message.system("Cached system"),
                                Message.user("Use tool"),
                            ),
                            tools = listOf(ToolDefinition("lookup", "Lookup item", schema)),
                            toolChoice = ToolChoice.Auto,
                            webSearch = WebSearchOptions(maxUses = 2, allowedDomains = listOf("docs.test")),
                            caching = PromptCaching(ttl = Duration.ofMinutes(5), messageBreakpoints = setOf(0)),
                            providerOptions = buildJsonObject { put("metadata", buildJsonObject { put("user_id", "u1") }) },
                        ),
                    ),
                )

                val handle = provider.submit(items)
                assertEquals(BatchHandle(AnthropicProvider.ID, "msgbatch_001"), handle)

                val recorded = server.takeRequest()
                assertEquals("POST", recorded.method)
                assertEquals("/v1/messages/batches", recorded.url.encodedPath)
                val body = Json.parseToJsonElement(recorded.body!!.utf8()).jsonObject
                val requests = body.getValue("requests").jsonArray
                assertEquals(2, requests.size)

                val req1 = requests[0].jsonObject
                assertEquals("item_1-ok", req1["custom_id"]?.jsonPrimitive?.content)
                val params1 = req1.getValue("params").jsonObject
                assertEquals("claude-sonnet-4-6", params1["model"]?.jsonPrimitive?.content)
                assertEquals(256, params1["max_tokens"]?.jsonPrimitive?.int)
                assertEquals("You are helpful", params1["system"]?.jsonPrimitive?.content)
                assertEquals("1h", params1.getValue("cache_control").jsonObject["ttl"]?.jsonPrimitive?.content)
                val outputConfig1 = params1.getValue("output_config").jsonObject
                assertEquals("high", outputConfig1["effort"]?.jsonPrimitive?.content)
                assertEquals("json_schema", outputConfig1.getValue("format").jsonObject["type"]?.jsonPrimitive?.content)

                val req2 = requests[1].jsonObject
                assertEquals("a".repeat(64), req2["custom_id"]?.jsonPrimitive?.content)
                val params2 = req2.getValue("params").jsonObject
                val systemBlocks = params2.getValue("system").jsonArray
                assertEquals("Cached system", systemBlocks[0].jsonObject["text"]?.jsonPrimitive?.content)
                assertEquals("5m", systemBlocks[0].jsonObject.getValue("cache_control").jsonObject["ttl"]?.jsonPrimitive?.content)
                val toolNames = params2.getValue("tools").jsonArray.map { it.jsonObject["name"]?.jsonPrimitive?.content }
                assertEquals(listOf("lookup", "web_search"), toolNames)
                assertEquals("u1", params2.getValue("metadata").jsonObject["user_id"]?.jsonPrimitive?.content)
            }
        }
    }

    @Test
    fun `status maps all processing statuses counts and metadata`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                val handle = BatchHandle(AnthropicProvider.ID, "msgbatch_status")

                data class Case(
                    val json: String,
                    val expectedState: BatchState,
                    val expectedCounts: Map<String, Long>,
                    val expectedProviderStatus: String,
                )

                val cases = listOf(
                    Case(
                        batchJson("msgbatch_status", "in_progress", processing = 3),
                        BatchState.RUNNING,
                        mapOf("processing" to 3L, "succeeded" to 0L, "errored" to 0L, "canceled" to 0L, "expired" to 0L),
                        "in_progress",
                    ),
                    Case(
                        batchJson("msgbatch_status", "canceling", processing = 1, canceled = 2),
                        BatchState.CANCELLED,
                        mapOf("processing" to 1L, "succeeded" to 0L, "errored" to 0L, "canceled" to 2L, "expired" to 0L),
                        "canceling",
                    ),
                    Case(
                        batchJson("msgbatch_status", "ended", processing = 0, succeeded = 2, errored = 1, resultsUrl = "https://api.anthropic.com/v1/messages/batches/msgbatch_status/results", endedAt = "2026-12-08T01:00:00Z"),
                        BatchState.COMPLETED,
                        mapOf("processing" to 0L, "succeeded" to 2L, "errored" to 1L, "canceled" to 0L, "expired" to 0L),
                        "ended",
                    ),
                    Case(
                        batchJson("msgbatch_status", "ended", processing = 0, errored = 2),
                        BatchState.FAILED,
                        mapOf("processing" to 0L, "succeeded" to 0L, "errored" to 2L, "canceled" to 0L, "expired" to 0L),
                        "ended",
                    ),
                    Case(
                        batchJson("msgbatch_status", "ended", processing = 0, canceled = 2),
                        BatchState.CANCELLED,
                        mapOf("processing" to 0L, "succeeded" to 0L, "errored" to 0L, "canceled" to 2L, "expired" to 0L),
                        "ended",
                    ),
                    Case(
                        batchJson("msgbatch_status", "ended", processing = 0, expired = 2),
                        BatchState.EXPIRED,
                        mapOf("processing" to 0L, "succeeded" to 0L, "errored" to 0L, "canceled" to 0L, "expired" to 2L),
                        "ended",
                    ),
                    Case(
                        batchJson("msgbatch_status", "ended", processing = 0),
                        BatchState.COMPLETED,
                        mapOf("processing" to 0L, "succeeded" to 0L, "errored" to 0L, "canceled" to 0L, "expired" to 0L),
                        "ended",
                    ),
                )

                for (case in cases) {
                    server.enqueue(jsonResponse(case.json))
                    val status = provider.status(handle)
                    assertEquals(handle, status.handle)
                    assertEquals(case.expectedState, status.state)
                    assertEquals(case.expectedCounts, status.counts)
                    assertEquals(case.expectedProviderStatus, status.metadata["providerStatus"])
                    assertEquals("2026-12-09T00:00Z", status.metadata["expiresAt"])
                    if (case.expectedState == BatchState.COMPLETED && case.expectedCounts["succeeded"] == 2L) {
                        assertEquals("https://api.anthropic.com/v1/messages/batches/msgbatch_status/results", status.metadata["resultsUrl"])
                        assertEquals("2026-12-08T01:00Z", status.metadata["endedAt"])
                    }
                    val req = server.takeRequest()
                    assertEquals("GET", req.method)
                    assertEquals("/v1/messages/batches/msgbatch_status", req.url.encodedPath)
                }
            }
        }
    }

    @Test
    fun `results stream maps succeeded errored canceled and expired items`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                val handle = BatchHandle(AnthropicProvider.ID, "msgbatch_res")
                val jsonl = listOf(
                    """{"custom_id":"ok-text","result":{"type":"succeeded","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[{"type":"thinking","thinking":"step 1","signature":"sig"},{"type":"text","text":"Hello","citations":[{"type":"web_search_result_location","url":"https://docs.test/a","title":"Doc A","cited_text":"Hello","encrypted_index":"idx"}]},{"type":"tool_use","id":"toolu_1","name":"lookup","input":{"answer":"hi"}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":7,"cache_read_input_tokens":20,"cache_creation_input_tokens":5}}}}""",
                    """{"custom_id":"ok-json","result":{"type":"succeeded","message":{"id":"msg_2","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[{"type":"text","text":"{\"answer\":\"yes\"}"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":4,"output_tokens":3}}}}""",
                    """{"custom_id":"err-rate","result":{"type":"errored","error":{"type":"error","request_id":"req_err_1","error":{"type":"rate_limit_error","message":"Rate limit exceeded"}}}}""",
                    """{"custom_id":"err-cancel","result":{"type":"canceled"}}""",
                    """{"custom_id":"err-expire","result":{"type":"expired"}}""",
                ).joinToString("\n") + "\n"

                server.enqueue(
                    MockResponse.Builder()
                        .setHeader("Content-Type", "application/x-jsonl")
                        .body(jsonl)
                        .build(),
                )

                val results = provider.results(handle)
                assertEquals(listOf("ok-text", "ok-json", "err-rate", "err-cancel", "err-expire"), results.map { it.id })

                val r1 = results[0]
                assertNull(r1.error)
                val msg1 = assertNotNull(r1.response)
                assertEquals(ModelTarget(AnthropicProvider.ID, "claude-sonnet-4-6"), msg1.target)
                assertEquals("Hello", msg1.text)
                assertEquals("step 1", msg1.reasoning)
                assertNull(msg1.structuredOutput)
                assertEquals(FinishReason.TOOL_CALLS, msg1.finishReason)
                assertEquals(Usage(inputTokens = 35, outputTokens = 7, cacheReadInputTokens = 20, cacheWriteInputTokens = 5), msg1.usage)
                assertEquals(listOf(ContentPart.ToolCall("toolu_1", "lookup", buildJsonObject { put("answer", "hi") })), msg1.toolCalls)
                assertEquals(listOf(WebSource("https://docs.test/a", "Doc A")), msg1.webSources)
                assertEquals("msg_1", msg1.providerMetadata["requestId"])

                val r2 = results[1]
                assertNull(r2.error)
                val msg2 = assertNotNull(r2.response)
                assertEquals(buildJsonObject { put("answer", "yes") }, msg2.structuredOutput)
                assertEquals(FinishReason.STOP, msg2.finishReason)

                val r3 = results[2]
                assertNull(r3.response)
                val err3 = assertNotNull(r3.error)
                assertEquals(AnthropicProvider.ID, err3.provider)
                assertEquals(ProviderErrorKind.RATE_LIMIT, err3.kind)
                assertEquals("Rate limit exceeded", err3.message)
                assertEquals("req_err_1", err3.requestId)

                val r4 = results[3]
                assertNull(r4.response)
                val err4 = assertNotNull(r4.error)
                assertEquals(ProviderErrorKind.UNKNOWN, err4.kind)

                val r5 = results[4]
                assertNull(r5.response)
                val err5 = assertNotNull(r5.error)
                assertEquals(ProviderErrorKind.TIMEOUT, err5.kind)

                val req = server.takeRequest()
                assertEquals("GET", req.method)
                assertEquals("/v1/messages/batches/msgbatch_res/results", req.url.encodedPath)
            }
        }
    }

    @Test
    fun `cancel and delete including 404 idempotence`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                val handle = BatchHandle(AnthropicProvider.ID, "msgbatch_cd")

                server.enqueue(jsonResponse(batchJson("msgbatch_cd", "canceling", processing = 1, canceled = 1)))
                val cancelled = provider.cancel(handle)
                assertEquals(BatchState.CANCELLED, cancelled.state)
                assertEquals("canceling", cancelled.metadata["providerStatus"])
                val cancelReq = server.takeRequest()
                assertEquals("POST", cancelReq.method)
                assertEquals("/v1/messages/batches/msgbatch_cd/cancel", cancelReq.url.encodedPath)

                server.enqueue(jsonResponse("""{"id":"msgbatch_cd","type":"message_batch_deleted"}"""))
                provider.delete(handle)
                val delReq1 = server.takeRequest()
                assertEquals("DELETE", delReq1.method)
                assertEquals("/v1/messages/batches/msgbatch_cd", delReq1.url.encodedPath)

                server.enqueue(jsonResponse("""{"type":"error","error":{"type":"not_found_error","message":"Batch not found"}}""", code = 404))
                provider.delete(handle)
                val delReq2 = server.takeRequest()
                assertEquals("DELETE", delReq2.method)
                assertEquals("/v1/messages/batches/msgbatch_cd", delReq2.url.encodedPath)
            }
        }
    }

    @Test
    fun `validates custom ids and batch preconditions before HTTP`() = runTest {
        MockWebServer().use { server ->
            server.start()
            AnthropicProvider(AnthropicConfig("secret", server.url("/").toString(), maxRetries = 0)).use { provider ->
                val baseRequest = ChatRequest(target, listOf(Message.user("hi")))

                for (badId in listOf("has space", "has.dot", "a/b", "x".repeat(65))) {
                    assertFailsWith<IllegalArgumentException> {
                        provider.submit(listOf(BatchItem(badId, baseRequest)))
                    }
                }
                assertFailsWith<IllegalArgumentException> { provider.submit(emptyList()) }
                assertFailsWith<IllegalArgumentException> {
                    provider.submit(listOf(BatchItem("dup", baseRequest), BatchItem("dup", baseRequest)))
                }
                assertFailsWith<IllegalArgumentException> {
                    provider.submit(
                        listOf(
                            BatchItem(
                                "fast",
                                baseRequest.copy(options = GenerationOptions(inferenceSpeed = InferenceSpeed.FAST)),
                            ),
                        ),
                    )
                }
                assertFailsWith<UnsupportedCapabilityException> {
                    provider.submit(listOf(BatchItem("json-mode", baseRequest.copy(responseFormat = ResponseFormat.Json))))
                }

                val wrongHandle = BatchHandle(ProviderId("openai"), "batch_1")
                assertFailsWith<IllegalArgumentException> { provider.status(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.results(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.cancel(wrongHandle) }
                assertFailsWith<IllegalArgumentException> { provider.delete(wrongHandle) }

                assertEquals(0, server.requestCount)
            }
        }
    }
}
