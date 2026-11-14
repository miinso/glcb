"""A test that runs a program built by emcc under node."""

_NODE = "@rules_nodejs//nodejs:runtime_toolchain_type"

def _wasm_node_test_impl(ctx):
    node = ctx.toolchains[_NODE].nodeinfo.node
    loaders = [f for f in ctx.files.binary if f.extension == "js"]
    if len(loaders) != 1:
        fail("%s must have exactly one .js output, got %d" % (ctx.attr.binary.label, len(loaders)))

    # The test starts in its runfiles tree, where short paths resolve. It
    # passes if the program exits with the expected status.
    launcher = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(
        launcher,
        "\n".join([
            "#!/usr/bin/env bash",
            "'%s' '%s' \"$@\"" % (node.short_path, loaders[0].short_path),
            "status=$?",
            "[ \"$status\" -eq %d ] && exit 0" % ctx.attr.exit_code,
            "echo \"exit status $status, expected %d\" >&2" % ctx.attr.exit_code,
            "exit 1",
            "",
        ]),
        is_executable = True,
    )
    return [DefaultInfo(
        executable = launcher,
        runfiles = ctx.runfiles(files = ctx.files.binary + [node]),
    )]

wasm_node_test = rule(
    implementation = _wasm_node_test_impl,
    doc = "Runs the .js loader of a wasm_cc_binary under node; passes if it exits with `exit_code`.",
    attrs = {
        "binary": attr.label(
            mandatory = True,
            doc = "A wasm_cc_binary with one .js output and the .wasm it loads.",
        ),
        "exit_code": attr.int(
            default = 0,
            doc = "The exit status the program is expected to end with.",
        ),
    },
    test = True,
    toolchains = [_NODE],
)
