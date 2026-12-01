"""SQLiteVecDocStore lived here while sqlite-vec lacked linux aarch64 wheels.

sqlite-vec 0.1.9 ships wheels for macOS arm64/x86_64, linux x86_64/aarch64, and
Windows amd64. The live store is ``llamabot.components.docstore.SQLiteVecDocStore``.
Install with ``pip install llamabot[sqlite-vec]``.
"""
