dependencies {
    api(project(":core"))
    api(libs.okhttp)
    implementation(project(":providers:openai-compatible"))

    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.okhttp.mockwebserver)
}
