dependencies {
    api(project(":core"))
    api(libs.okhttp)

    testImplementation(libs.okhttp.mockwebserver)
    testImplementation(libs.kotlinx.coroutines.test)
}
