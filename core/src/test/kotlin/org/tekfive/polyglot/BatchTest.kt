package org.tekfive.polyglot

import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class BatchTest {
    private val providerId = ProviderId("batch-test")
    private val otherId = ProviderId("other")
    private val target = ModelTarget(providerId, "test-model")

    @Test
    fun `PolyglotClient routes submit, status, results, cancel, and delete to BatchProvider`() = runTest {
        val submitted = mutableListOf<BatchItem>()
        var deleted: BatchHandle? = null
        var cancelled: BatchHandle? = null
        val handle = BatchHandle(providerId, "batch-123")
        val provider = object : BatchProvider {
            override val id = providerId
            override val capabilities = setOf(Capability.CHAT, Capability.BATCH, Capability.JSON_OUTPUT)
            override suspend fun submit(items: List<BatchItem>): BatchHandle {
                submitted += items
                return handle
            }

            override suspend fun status(handle: BatchHandle): BatchStatus =
                BatchStatus(handle, BatchState.COMPLETED, mapOf("completed" to 1L), mapOf("outputFileId" to "file-1"))

            override suspend fun results(handle: BatchHandle): List<BatchResult> =
                listOf(BatchResult("item-1", ChatResponse(target, listOf(ContentPart.Text("""{"ok":true}""")))))

            override suspend fun cancel(handle: BatchHandle): BatchStatus {
                cancelled = handle
                return BatchStatus(handle, BatchState.CANCELLED)
            }

            override suspend fun delete(handle: BatchHandle) {
                deleted = handle
            }
        }
        val client = PolyglotClient(listOf(provider))
        val item = BatchItem("item-1", ChatRequest(target, listOf(Message.user("hi")), responseFormat = ResponseFormat.Json))

        assertEquals(handle, client.submitBatch(listOf(item)))
        assertEquals(listOf(item), submitted)
        val status = client.batchStatus(handle)
        assertEquals(BatchState.COMPLETED, status.state)
        assertEquals(mapOf("outputFileId" to "file-1"), status.metadata)
        assertEquals(1, client.batchResults(handle).size)
        assertEquals(BatchState.CANCELLED, client.cancelBatch(handle).state)
        assertEquals(handle, cancelled)
        client.deleteBatch(handle)
        assertEquals(handle, deleted)
    }

    @Test
    fun `rejects empty batch, duplicate IDs, blank IDs, mixed providers, and fast serving speed`() = runTest {
        val provider = object : BatchProvider {
            override val id = providerId
            override val capabilities = setOf(
                Capability.CHAT,
                Capability.BATCH,
                Capability.INFERENCE_SPEED_STANDARD,
                Capability.INFERENCE_SPEED_FAST,
            )

            override suspend fun submit(items: List<BatchItem>): BatchHandle = BatchHandle(providerId, "b-1")
            override suspend fun status(handle: BatchHandle): BatchStatus = BatchStatus(handle, BatchState.QUEUED)
            override suspend fun results(handle: BatchHandle): List<BatchResult> = emptyList()
        }
        val client = PolyglotClient(listOf(provider))

        assertFailsWith<IllegalArgumentException> { BatchItem("  ", ChatRequest(target, listOf(Message.user("hi")))) }
        assertFailsWith<IllegalArgumentException> { BatchHandle(providerId, "") }
        assertFailsWith<IllegalArgumentException> { client.submitBatch(emptyList()) }
        assertFailsWith<IllegalArgumentException> {
            client.submitBatch(
                listOf(
                    BatchItem("dup", ChatRequest(target, listOf(Message.user("a")))),
                    BatchItem("dup", ChatRequest(target, listOf(Message.user("b")))),
                ),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            client.submitBatch(
                listOf(
                    BatchItem("a", ChatRequest(target, listOf(Message.user("a")))),
                    BatchItem("b", ChatRequest(ModelTarget(otherId, "m"), listOf(Message.user("b")))),
                ),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            client.submitBatch(
                listOf(
                    BatchItem(
                        "fast",
                        ChatRequest(target, listOf(Message.user("a")), options = GenerationOptions(inferenceSpeed = InferenceSpeed.FAST)),
                    ),
                ),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            BatchHandle(otherId, "b-1").requireProvider(providerId)
        }
    }

    @Test
    fun `rejects providers without Capability BATCH or missing per-item capabilities`() = runTest {
        val chatOnly = object : ChatProvider {
            override val id = providerId
            override val capabilities = setOf(Capability.CHAT)
            override suspend fun complete(request: ChatRequest): ChatResponse =
                ChatResponse(target, listOf(ContentPart.Text("ok")))
        }
        val batchWithoutImages = object : BatchProvider {
            override val id = otherId
            override val capabilities = setOf(Capability.CHAT, Capability.BATCH)
            override suspend fun submit(items: List<BatchItem>): BatchHandle = BatchHandle(otherId, "b-1")
            override suspend fun status(handle: BatchHandle): BatchStatus = BatchStatus(handle, BatchState.QUEUED)
            override suspend fun results(handle: BatchHandle): List<BatchResult> = emptyList()
        }
        val client = PolyglotClient(listOf(chatOnly, batchWithoutImages))

        val unsupportedBatch = assertFailsWith<UnsupportedCapabilityException> {
            client.submitBatch(listOf(BatchItem("1", ChatRequest(target, listOf(Message.user("hi"))))))
        }
        assertEquals(Capability.BATCH, unsupportedBatch.capability)

        val unsupportedImage = assertFailsWith<UnsupportedCapabilityException> {
            client.submitBatch(
                listOf(
                    BatchItem(
                        "img",
                        ChatRequest(
                            ModelTarget(otherId, "m"),
                            listOf(Message(MessageRole.USER, listOf(ContentPart.Image(ContentSource.Base64("AAAA", "image/png"))))),
                        ),
                    ),
                ),
            )
        }
        assertEquals(Capability.IMAGE_INPUT, unsupportedImage.capability)
    }

    @Test
    fun `BatchStatus keeps source compatibility with 3-arg constructor and default delete is a no-op`() = runTest {
        val handle = BatchHandle(providerId, "b-1")
        val legacy = BatchStatus(handle, BatchState.RUNNING, mapOf("total" to 2L))
        val explicit = BatchStatus(handle, BatchState.RUNNING, mapOf("total" to 2L), emptyMap())
        assertEquals(legacy, explicit)
        assertTrue(legacy.metadata.isEmpty())

        val provider = object : BatchProvider {
            override val id = providerId
            override val capabilities = setOf(Capability.CHAT, Capability.BATCH)
            override suspend fun submit(items: List<BatchItem>): BatchHandle = handle
            override suspend fun status(handle: BatchHandle): BatchStatus = legacy
            override suspend fun results(handle: BatchHandle): List<BatchResult> = emptyList()
        }
        provider.delete(handle)
    }
}
