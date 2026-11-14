// Feature: wasm_node_test (tools/wasm/node_test.bzl) reports what the program did
//
// Scenario: a program's exit status reaches the test
//   Given a program built by emcc that exits with status 3
//   When it runs under node in a test that expects status 3
//   Then the test passes
//   And it would fail if the launcher lost the status or reported its own
int main() {
    // Given
    return 3;
}
