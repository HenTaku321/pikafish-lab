# Pikafish Lab

Standalone Linux x86-64 AVX2 Xiangqi UCI research engine. Based on
[official-pikafish/Pikafish](https://github.com/official-pikafish/Pikafish/commit/532c3ff216ce820e93139ba221601e36d24053ee).
See [GPLv3](engine/Copying.txt), [authors](engine/AUTHORS) and the [upstream notes](engine/README.md).
Modifications are in the Git history following the source import. Publish source and license with binaries.

Only GitHub Actions builds the engine. The matching NNUE is external; its checksum is pinned in the workflow.
No game corpus, neural weights, accounts or local match records are distributed. Human game source:
[Xiangqi.com Game Database](https://play.xiangqi.com/game-database), for authorized research use only.
