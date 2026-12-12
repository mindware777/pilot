package com.mindware.pilot

import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * HTTP(S) backend for pilot on Android (Android's own TLS and certificate store).
 * Called from Rust over JNI: keep names and signatures in sync with pilot/src/android/http.rs.
 * Apps include this file via Gradle (`sourceSets["main"].java.directories.add(".../pilot/android/kotlin")`).
 */
class PilotHttp private constructor(
    private val conn: HttpURLConnection?,
    private val body: InputStream?,
    @JvmField val status: Int,
    /** Response headers as "Name: value" lines. */
    @JvmField val headers: String,
    /** Non-empty when the request failed before a response arrived. */
    @JvmField val error: String,
) {
    /** Reads up to `len` bytes into `buf`; -1 at end of body, -2 on error. */
    fun read(buf: ByteArray, len: Int): Int =
        try {
            body?.read(buf, 0, len) ?: -1
        } catch (e: Exception) {
            -2
        }

    fun close() {
        try {
            body?.close()
        } catch (_: Exception) {
        }
        conn?.disconnect()
    }

    companion object {
        /** `headers` is "Name: value" lines. Follows same-protocol redirects. */
        @JvmStatic
        fun open(url: String, headers: String, timeoutMs: Int): PilotHttp =
            try {
                val conn = URL(url).openConnection() as HttpURLConnection
                conn.connectTimeout = timeoutMs
                conn.readTimeout = timeoutMs
                conn.instanceFollowRedirects = true
                for (line in headers.lineSequence()) {
                    val i = line.indexOf(':')
                    if (i > 0) conn.setRequestProperty(line.substring(0, i).trim(), line.substring(i + 1).trim())
                }
                val status = conn.responseCode
                val stream = if (status >= 400) conn.errorStream else conn.inputStream
                val lines = buildString {
                    for ((name, values) in conn.headerFields) {
                        if (name == null) continue
                        for (v in values) append(name).append(": ").append(v).append('\n')
                    }
                }
                PilotHttp(conn, stream, status, lines, "")
            } catch (e: Exception) {
                PilotHttp(null, null, -1, "", e.toString())
            }
    }
}
