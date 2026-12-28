# Pikafish Lab

Standalone Linux x86-64 AVX2 Xiangqi UCI research engine. Based on
[official-pikafish/Pikafish](https://github.com/official-pikafish/Pikafish/commit/532c3ff216ce820e93139ba221601e36d24053ee).
See [GPLv3](engine/Copying.txt), [authors](engine/AUTHORS) and the [upstream notes](engine/README.md).
Modifications are in the Git history following the source import. Publish source and license with binaries.

Only GitHub Actions builds the engine. The matching NNUE is external; its checksum is pinned in the workflow.
The diagnostic prerelease contains frozen human weights, anonymized move prefixes and diagnostic records,
not the game database, accounts or formal match sets. Human game source:
[Xiangqi.com Game Database](https://play.xiangqi.com/game-database), for authorized research use only.

## 构建和运行

这是独立的 UCI 引擎。模型只在合法的近等价候选之间抽样，不修改分数、不替代 NNUE。
未加载策略文件的普通 UCI 进程不是 B 组交付版本。实验不连接在线对局，也不写入客户端。

- 只用 GitHub Actions 的 Linux UCI 工作流编译引擎。提交并推送完整的 main 后运行
  `gh workflow run linux.yml --ref main`，确认成功后执行 `./get-build RUN_ID`。
  下载器检查远端和本地提交、工作流、产物及校验和。运行时还要有对应 NNUE（见 lab/paths.py）。
- 运行环境：Linux x86-64 AVX2、systemd 用户会话、cgroup v2、Python 3.11+、NumPy、gh。
  轻量测试：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 ionice -c 3 python3 -B -m unittest discover -s tests -v`。
  Linux UCI 只做合成测试和 UCI 冒烟测试。独立诊断工作流使用下述公开输入包，不发布正式赛场。
- 工作目录为仓库根。每个阶段都通过 `./run` 启动，数据写到仓库外的 `../output/pikafish-lab/`。
  单一服务共用 1 核 CPU 配额、1 GiB 内存软限、1.5 GiB 硬限、禁止交换，nice 15、空闲 I/O。
  可用内存不足 2 GiB 时终止当前工作进程，回到 3 GiB 后从断点重启。磁盘剩余小于 30 GiB 时停止。

~~~sh
./run check
./run --background campaign --expand
./run status
journalctl --user -u pikafish-lab.service --no-pager -n 10
./run stop
~~~

停止后须先确认服务退出并手动移走状态目录里的 STOP 文件，再用同一命令恢复。不要并发启动。
默认 campaign 采到首批 1000 局即停止采集，全量复验每手合法着法，分阶段训练并配对。
如已有采集作业，等它退出后加 --require-sample 可禁止再次发起首批请求。
开启 --expand 时，仍可继续主集的同档 A/B 对照每完成一组序号，退出所有赛场进程后最多追加 10 次请求；
试验结束后继续剩余全库导出。省略 --expand 则不追加。首轮模型始终只使用第一批棋谱，追加不影响它。
收到 429 或 Retry-After 时保留检查点并退出，冷却期后手动恢复。无登录、无并发、请求起点至少相隔 3 秒。

### 残局保护与中局搜索对照

B 组仍逐手运行模型。当前盘面双方车、炮、马合计不超过两枚时，不抽样次选；
这些回合记为 sparse_turns，仍计入总着数。禁着、避重和终局仍由原裁判处理。

保持压力、权重、种子及首批样本固定，只扫描中局搜索档位：

~~~sh
./run --background campaign --require-sample --pressures 48 --initiatives 0 1 2 --expand --expect-commit "$(git rev-parse HEAD)"
~~~

LabInitiative 默认是 0（不调整晚着缩减）。1 和 2 在非简化根局面、己方前三次 PV 行棋中，
对非吃子的将军或车马炮兵过河着最多减轻一层或两层晚着缩减，不给着法加分，不改变规定深度。
同档 A/B 的搜索配置相同，每档从第 1 局配对。B 组一旦通过主集即停止扫描，进入盲测。
单独复盘用 arena 的 --initiative 和 --pressure 指定对应参数。配对时全局 progress.txt 显示 B 组，
A 组仍有独立记录。

### 末轮根深度对照

原搜索在窗口重搜时可能缩减传给根搜索的深度，UCI 的 `depth` 仍是迭代编号。
`LabFullRootDepth=1` 仅在固定深度的最后一轮，让各条 PV 的每次窗口重搜都使用请求的根深度。
它不增加迭代上限，不关闭树内的剪枝或缩减，也不改变评估、真人权重、对手或裁判。
默认值是 0，保留原缩深。两组使用同一开关值。

~~~sh
./run --background campaign --require-sample --pressures 48 --initiatives 2 --full-root-depth 1 --expect-commit "$(git rev-parse HEAD)"
~~~

赛场把 `info string lab-root-depth` 记录到搜索缓存，核对目标根深度、实际最小根深度、完成线数和搜索次数；
开启后如最小根深度不等于请求值，则停止并报错。该记录不是 `seldepth`，也不承诺每个分支都搜索到同一深度。
复盘时沿用同一 `--full-root-depth` 参数。新版本独立从第 1 局开始，不能与旧纪录合并计分。

### 自然和棋时钟对照

可选 `LabNaturalClock=1` 让试验引擎在搜索中预判固定裁判的自然和棋时钟：吃子清零，
按当前行棋方扣除己方第 10 次之后的将军，满 100 个有效半回合时仍先检查将死或困毙。
裁判、对手、272 半回合上限、终局计分、NNUE 和模型都不变；该开关不替代裁判的长将长捉规则。
默认值保持 0。完整走子历史用于精确计数；只有 FEN 时无法恢复之前的将军次数。
接近自然和棋时约束空步剪枝和置换表复用，两组用同一开关值。
赛场记录 `info string lab-natural-clock`，校验生效值和双方时钟的合法范围。

~~~sh
./run --background campaign --require-sample --pressures 48 --initiatives 2 --full-root-depth 1 --natural-clock 1 --expect-commit "$(git rev-parse HEAD)"
~~~

复盘同一实验须加 `--natural-clock 1`；从第 1 局起使用独立结果和缓存。

### 保留中局进攻子力对照

`LabTension=1` 在原 NNUE 静态评分之后，对接近均势且双方仍有进攻子力的搜索局面给予根方有限偏好。
偏好最多 96 个引擎内部评分单位，随分差增大或任一方车、马、炮总价值减少而淡出；
分差达 240 个内部单位或任一方进攻子力价值不超过一辆车时为零。它不改变终局分值或真实裁定，
不修改 NNUE 权重、深度或真人次选门槛，默认关闭。A/B 使用同一搜索设置，只有 B 启用策略模型。
该开关使用独立的置换表键，不改变判重与抽样种子；赛场逐手校验 `lab-tension` 生效记录。

~~~sh
./run --background campaign --require-sample --pressures 48 --initiatives 2 --full-root-depth 1 --natural-clock 1 --tension 1 --expect-commit "$(git rev-parse HEAD)"
~~~

对照从第 1 局开始，复盘须使用相同参数；本开关不是棋力提升的保证。

### 末轮靠后根着复搜对照

锁定根调用深度并不取消靠后根着的浅搜。`LabRootRecheck=1` 需同时启用 `LabFullRootDepth=1`：
只在固定深度末轮，对已缩深且离零窗门槛不超过 32 个引擎内部评分单位的非决定性 fail-low 着法，
用未作该次缩减的子深度复搜。前两条 PV 各最多复搜两个不同根着，窗口重试不重置预算；
只有过门槛才继续原 PV 搜索。默认关闭。不增加迭代深度、不加分、不改变 NNUE、真人模型、对手或裁判。

赛场和缓存复盘校验 `lab-root-lmr` 与 `lab-root-recheck` 记录；后者包含两条 PV 的复搜次数、
过门槛次数和复搜节点数，不把过门槛视为换着或棋力提升。两组使用同一开关值：

~~~sh
./run --background campaign --require-sample --pressures 48 --initiatives 2 --full-root-depth 1 --natural-clock 1 --tension 1 --root-recheck 1 --expect-commit "$(git rev-parse HEAD)"
~~~

复盘同轮须加 `--root-recheck 1`。新轮从第 1 局开始，不合并旧轮结果。

### 静态搜索的非吃子将军对照

`LabQuietChecks=1` 仅在普通搜索到达叶端后、当前方未被将军时，额外考虑通过 SEE 的合法非吃子将军。
它在吃子候选之后展开；每条静态搜索分支最多用一次，之后只走原有的吃子和应将搜索。
额外候选与普通静态搜索使用隔离的置换表键，不改变原 NNUE、指定根深度、真人抽样、对手或裁判。
默认关闭；开启实验时 A/B 使用相同设置。`lab-quiet-checks` 记录实际搜索数及截断数，
不把命中数当成胜率。是否进入正式对局，先看独立局面的固定深度诊断。

### 同局续弈诊断

`./run continuation NAME --commit SHA --model PATH [赛场参数]` 在同一个限额服务中，
对每个诊断起点串行比较原 B 配置、只禁用真人模型、只翻转 `LabTension`。
从相同完整历史出发，实验侧深度 17、官方对手深度 14；对手从第一手起独立搜索，不沿原谱。
使用原裁判及 272 半回合上限，不计入百局，不读取盲测。

在状态目录 `diagnostics/NAME/` 准备 `cases.json`：1–4 个对象，每个包含 `id`、
合法 ICCS `history`、同奇偶且递增的候选半回合列表 `plies`（最后一个等于历史长度）、
以及从当前行棋方看的官方深度 14 分数区间 `cp: [下限, 上限]`。只使用合成历史或已结束主集对局，
预先声明候选范围；采用首个没结束、没被判警且落在区间内的起点，没找到则停止。

计划、逐分支终局、搜索缓存和赛后每隔 20 半回合的固定对手评分都保存在该目录；
评分只用于诊断，不判定赛果。用相同参数加 `--replay` 可只读缓存和原裁判复盘，
不会新开引擎搜索。

### 实战价值试验：配对续弈 v1

只检验同一局面改走另一着是否改变终局，不训练、不自动扩样、不参加晋级。
等 `practical-v1 --promote` 完整退出且已复盘，结论为 `screen_failed` 或 `main_failed` 后，
在本功能的干净工作树执行。若已预约盲测，禁止开新局。沿用同一限额服务，不并发、不自动排队。

~~~sh
commit=$(git rev-parse HEAD)
./run --background paired-pilot v1 --expect-commit "$commit"
./run status
# 正常退出后可再次只读核验；中断续跑用原命令，不加 --replay
./run paired-pilot v1 --expect-commit "$commit" --replay
~~~

`--expect-commit` 锁定试验脚本提交，搜索复用已安装的原 B Actions 工件（34a8150），
核对引擎、NNUE、首批模型权重和训练分区指纹，不依赖最新的 training.json。
只从前 1000 局中的 804 局训练谱选题，排除和棋。种子 166 分别确定整局顺序和原负方
第 7–48 回合的一个行棋前缀，去掉重复和镜像前缀。最多检查 128 个起点，选满 8 对即停，
不足不补。两着必须通过原 B 抽样门槛、裁判和主动选择检查，排除已终局历史和一步终局。

全部起点先冻结，再逐对强制首着 PV1 / PV2。此后原 B 深度 17、固定对手深度 14，
保留完整历史，双方不沿谱，含原历史的 272 半回合上限及弱子例外照旧。
首着保留原模型推理和本来会走的着法，不计入后续主动次选的分子、分母。
潜在增胜、反向风险分别指相对原 B 非胜换胜、胜换非胜；未决 U 单列，不当和棋。
负棋或违规先查安全；有胜和分歧才讨论扩样。缓存复盘不等于独立复赛或棋力证明。

状态目录 `diagnostics/paired-pilot-v1/` 保存 plan.json、starts.json、分支记录、独立 search.sqlite3、
running.json 和 summary.json。自动用缓存和原裁判复核后生成 report.md 与 verified.json。
只读复盘遇到缺失或内容不符即失败，不新开搜索。计算成本按选点、各分支分别记录，
CPU 取服务 cgroup 增量，运行时间不含守护程序的内存等待；暂停只计自动恢复前的等待，
不计人工停机。新搜索毫秒数不重复计算缓存命中或复盘；中断未返回的搜索只体现在运行成本中。

### 单独运行各阶段

~~~sh
./run --background collect --limit 1000
./run --background train --size 1000
./run --background arena --group B --limit 1
./run arena --group B --replay
~~~

每条命令完成后再运行下一条。collect 的 --limit 指累计有效局数，0 表示完整导出。
训练默认 5 轮，单线程 NumPy Adam，整局和镜像去重后按哈希整局分组，训练集做左右增强，
黑方以己方视角翻转。14×90 输入经 64、32 两层隐藏层输出 2086 种着法；只对合法着法计算 softmax。
按验证集 NLL 选检查点，冻结后报告测试集 Top1、Top3、NLL 和真人实际着法排名分布。
排名分布是预测偏差，不代表棋力或真人着法的引擎分损失。模型没有按棋手等级或用时分档。
模型目录为 models/<signature>/，内含 resume.npz、metrics.json 和 policy.lab。

### 本地离线赛场

只读使用相邻 mobile 仓库的固定百局、原版 engine.py、goal.py 和 Dart rules.dart；路径和指纹见
lab/fixtures.py。比赛用棋谱和训练用大师谱相互独立。旧精准实战为深度 14 双线；原胜方只在历史
完全一致时沿谱，否则用固定官方引擎深度 14 单线。原负方第 7 回合接手，双方逐手清表，单线程，Hash 16 MiB。
A 组关闭模型，仅诊断；B 组强制策略加载成功和逐手推理记录。试验均为深度 17 双线。
默认压力依次 24、48、12，每个配置独立从第 1 局开始。缓存按完整历史、引擎配置、深度及线数隔离。

- 同一序号先跑 B、再跑 A。B 组出现首负、首个未决或第 11 局和棋，赛果落盘后立即停该档，
  不再开 A 组对局或插入采集，断点恢复也一样。A 组单独触发停轮不阻止 B 组；只读复盘仍核对已记录的对局。
  含开局 272 半回合上限；
  仅按原裁判和弱子例外判和。100 局至少 90 胜，至多 10 和，无负局、未决、违规负。
  主动近等价次选至少占己方着数 2%，不含被迫、避重、警告和直接裁定和棋。耗时只报告。
- 只有 B 组主集通过才打开另 16 局盲测。负局和未决不得增加，已裁定配对净改善非负，棋风和违规要求不变。
  首次读取名单前以 holdout-lock.json 保留该盲测给唯一冻结版本；此后只允许该版本恢复或只读复盘。
  盲测结束后不再调参。仅两阶段通过且缓存复盘一致才写入 campaigns/<id>/qualified.json，不会自动发布。
- 状态目录下的 audit.json、training.json、campaign.json、playing.json 和 arena/<组>/<版本>/status.json
  区分样本、训练、对局与验收状态。每轮的 progress.txt 来自原计分器，逐手数据保存在 search.sqlite3。
  policy 中 inferences 是有模型推理记录的己方回合，eligible 是引擎准许抽样的回合，picked 是引擎抽中第二着，
  quiet_alt 才是规则过滤后计入验收的主动次选；gap_0 至 gap_6 为实际分差计数。不会把强制扩线重复计为多个回合。

### UCI 示例（首轮 B 组）

将路径替换为对应绝对路径；必须检查 LabPolicy ready 及每次搜索返回的 info string lab policy=1。
默认种子 166，LabNearEqualCp=6、LabMaxTopCp=40、LabTau=8。切换为对照时设置 LabPolicyWeight=0。
标准 UCI 不包含离线 Dart 裁判；复现验收请使用赛场而非以下单次搜索。

~~~text
uci
setoption name Threads value 1
setoption name Hash value 16
setoption name EvalFile value /path/to/pikafish.nnue
setoption name MultiPV value 2
setoption name LabPressure value 24
setoption name LabPolicyFile value /path/to/policy.lab
setoption name LabPolicyWeight value 100
ucinewgame
isready
position startpos
go depth 17
~~~

### 四方案独立小测

在干净的、已安装对应 Actions 工件的 main 执行（需保留 d6d95d5 对照工件）。只做筛选：

~~~sh
./run --background screen practical-v1 --expect-commit "$(git rev-parse HEAD)"
./run status
~~~

服务退出后同名命令加 --replay 只读复盘，或加 --promote 自动复盘后按排名正式验收。
直接使用 --promote 也会先完成筛选及缓存复盘。进度、两批起点、逐局记录、隔离缓存、汇总及最终结论
在状态目录 diagnostics/practical-v1/。同名计划如输入变化则拒绝恢复。没有合格者时写入 screen_failed
并以非零状态退出，不是正式比赛结果。停止或中断后重用同一提交和命令。旧 continuation-tension-v1
须在 bbd8081 对应代码上用原 d6d95d5 工件复盘，不能用新的适配器签名代替。

固定前 2100 局，前 1000 局为原模型，前 1800 局扩训，最后 300 局仅用于诊断，不参考赛果；
排除与前 1800 局前 12 个半回合相同或镜像的开局，按整谱哈希排序，每个开局至多一次。
先选 60–149 半回合车马炮总数 ≤4、评分 0–40 的残局，再选 24–63 半回合车马炮总数 >4、
评分 16–80 的小优和 −15–15 的均势中局。取首个无警告、未结束、符合配额的前缀；按类别和颜色
交替分配批次，每批 4/4/8 局、红黑各半。官方深度 14 从起点独立搜索；全部实验 B 深度 17，
保留原规则和 272 上限。盲测名单不会参与出题。

LabPractical（--practical）0 关闭；1 按两着走后对方安全应手差至少 3 且双方均至少 2 合法着，
2 按四个半回合后己方车马炮不少且过河车马炮兵更多，均仅在原抽样区间调整第二着相对第一着
的 logit ±0.5；3 在根局面车马炮合计 ≤4 时为主变化前六个半回合安全、非应将、非吃子靠后着
恢复最多一层缩减。方案 4 只换扩训模型，不开新策略。诊断基准是同一构建的模式 0、原模型。

每批独立多赢至少一局、无逐局新增负棋/未决、无违规负、全部己方回合有推理且主动次选 ≥2% 才通过。
同批基准只跑一次。两批均通过后按合计增胜降序、负/未决升序、编号升序依次打正式赛，
首个通过百局并复盘一致的 B 组才可预约盲测，预约后禁止新试验。只有主集和盲测均合格且完整复盘一致，
才在私有状态目录 delivery/<version>/ 生成含 NNUE、真人权重、源码来源、校验和及报告的本地交付包。
run-b 是锁定参数的 UCI 入口，普通裸引擎不是交付预设；正式比赛和复盘请始终使用原赛场。

### 云端诊断与本机交接（v1）

仅限已冻结的 practical-v1。原 main 保持 34a8150，另一个工作树为 paired-pilot-v1。
不回写本机运行目录，不改编译工作流。用 gh 在分支工作树执行命令。不要同时在本机和云端续跑。

- 输入：cloud/pack.py 只提取两套 policy.lab、最小指标、两批 32 个起点、20 条对照搜索、
  原训练分区确定的 128 个历史前缀、裁判源码和依赖、固定对手及对应源码和许可。
  发布前检查 tar 清单和 SHA-256；不上传完整数据库、账号、原包配置、正式百局或盲测题库。
  发布目标为 lab-inputs-v1 预发布，输入名 inputs-v1.tar.gz，摘要固定在 cloud/setup.sh。
  原始引擎来自两次已成功的 Linux UCI 工件，过期或摘要不一致就停止，不重新编译或替换。
- 分支推送只做预检：GitHub hosted Ubuntu 24.04，原始二进制、Dart VM、NNUE 和裁判校验后，
  验证全部起点及 20 次实搜（仅忽略计时）。不推进小测。搜索和复盘在隔离网络的 systemd 服务中运行，
  单核，内存软限 1 GiB、硬限 1.5 GiB，禁止交换。云端临时盘启动门槛为 2 GiB，不改本机 30 GiB 保留线。
- 仅预检成功且确定交接时，在主工作树执行 ./run stop，等待服务退出并保留 STOP。
  回到相同提交的分支工作树，执行以下一次性交接。快照只包括本轮小测记录和通过 SQLite 读取的
  moves 表（包括已提交的 WAL），先核对局数及摘要，决不能直接复制正在使用的数据库文件。

~~~sh
# preflight 是本次成功的分支预检运行编号；以下步骤不要对已交接的实验重复执行。
python3 -B cloud/transfer.py snapshot "$preflight"
file="../output/pikafish-lab/cloud-v1/handoff-$preflight.tar.gz"
sha=$(sha256sum "$file" | cut -d' ' -f1)
gh release upload lab-inputs-v1 "$file"
git push origin "HEAD:refs/tags/lab-screen-v1-$preflight-$sha"
~~~

- 标签绑定同一驱动提交、预检与交接包摘要。云端重新预检，复算已完成局，缺缓存或记录不符即停。
  复用原实验键，另记 transport.json 中的真实云端软件指纹和本机包配置摘要。云端不重选题，
  不训练、不晋级。两批筛选有入围者就等本机正式验收；只有确认无入围者才执行配对续弈，
  最多 8 对、16 盘，独立缓存。工作流成功只表示执行和复盘完成，不表示棋力达标。
- Artifacts 保留 30 天，依次为 batch1、screen、result。失败后先检查日志，不能点击 Re-run jobs。
  核实没有别的工作进程、没有盲测预约，且有涵盖所有已完成局的最新断点，才可使用原提交推送标签
  lab-resume-v1-失败运行编号-工件名-内部tar.gz的64位SHA256。外层 zip 摘要不是内层摘要。
  若配对阶段中断且无该阶段最新完整断点，暂停核对预算，不从旧批次重跑。
- 查看和取回：将 run_id 设为成功的标签运行编号。仅在云端全部结束后手动归档本轮 STOP，
  保留原断点。复盘使用本机的完整原始选点流程、两套权重、裁判与原训练分区，只读搜索缓存。
  缺少任一项则停止。结果在状态目录 cloud-v1/运行编号/diagnostics/，不会覆盖本机 48 局等历史记录。

~~~sh
gh run view "$run_id" --json status,conclusion,jobs
python3 -B cloud/fetch.py "$run_id"
state=../output/pikafish-lab
mv -n "$state/STOP" "$state/STOP.cloud-$run_id"
./run cloud-replay "$run_id"
~~~

### 配对续弈 v2：32 对新样本，预先固定一条预测规则

这是一次独立诊断，不运行小测、训练、晋级、正式赛或盲测。不重跑 v1，不使用本机交接时的半成品。
输入由已在原赛场复盘的 52208244817 和原 804 局训练分区重建。先检查 v1 外层 ZIP、提取记录、
复盘日志、筛选失败结论和 8 对结果；旧赛果只作描述性汇总，不参与 v2 检验。严格复用原 B 引擎与
真人权重、原裁判、深度 17 双候选和官方深度 14 单线、逐手清表、272 半回合上限及弱子例外。

- 只用原负方第 7–48 回合。排除 v1 已检查的 86 个起点对应的前 12 半回合开局及镜像。
  依原种子和排序，每个开局仅用一局，首选回合与 v1 同算法，再按固定哈希抽至多三个候补回合，
  逐轮扫描，另按盘面（含镜像和轮走方）去重。247 个开局，986 个候选前缀。
  每个开局最多入选一对，沿用 v1 选点门槛，取最先合格的 32 对；不足则不续弈，不自动补样。
- 先封存全部起点、原 B 的实际选择和预测，再独立强制 PV1、PV2 各续一盘，之后恢复原策略。
  预测仅看原 B 两条主变化：分别在第 2、4、6 个半回合后统计己方已过河且距对方九宫中心
  曼哈顿距离不超过 4 的车马炮兵数。三次合计相差至少 2 且较高一线无重复盘面则取较高者，
  否则保留原 B；不足六个半回合也保留原选。首着干预不计主动次选。无任何额外实战搜索。
- 仅新样本按入选次序奇偶分为两组，每组 16 对。比较冻结预测与原 B，分列 W/D/L/U。
  仅当两组均净增胜、单侧精确配对符号检验 p ≤ 0.05（仅计胜/非胜不一致对）、逐局无新增负/未决、
  所选分支无负棋或违规、全程推理且所选分支后续主动次选率 ≥ 2% 时报告诊断信号。它不是正式通过。
  对手偏离预期应手、答后己方首次既有深度 17 顶分与初始候选之差、重复局面和残局只作事后分析；
  偏离或分差不直接判错。每条主变化的实际应手、分差及后续状态见 summary.json。
  训练分区内留出的新配对不是外部测试集。无论结果如何，不自动训练、扩样或触发下一轮。

在干净的 paired-pilot-v2 工作树执行 python3 -B -m cloud.paired_v2 prepare，核对前缀及摘要后，
将状态目录 cloud-v2/prefixes-v2.json 作为 lab-inputs-v2 预发布的唯一附件。分支推送只做预检。
预检通过后用同一提交的 lab-paired-v2-32 标签启动一次。独立工作流 paired-v2.yml 在受限服务内
重新预检，封存 starts、pair08、pair16、pair24、result，保留 30 天。不可点击 Re-run jobs。
失败时须确认最新 interrupted 工件完整、无并行实验和盲测预约；只允许原提交、原计划使用
lab-paired-v2-resume-失败运行编号-内部tar.gz摘要 恢复，已有记录逐项只读复算，缺口即停。
没有完整断点则暂停，不从较早批次自动重跑。

云端成功后，使用同一提交执行 python3 -B -m cloud.paired_v2 fetch RUN_ID，结果隔离于
状态目录 cloud-v2/RUN_ID/paired-pilot-v2/。确认本机服务空闲后临时归档 STOP，执行
./run cloud-replay --paired-v2 RUN_ID，完成后恢复 STOP。仅复算起点、缓存对局与汇总，
不覆盖原赛场。以 Paired v2 replay verified 为本地验证成功标记。


### 中局优势保护 v3（仅诊断，不自动晋级）

独立分支 mid-v3，原引擎、原 B 的 1000 局快照真人权重、NNUE、种子 166、双方逐手清表和裁判均固定。
不改变二进制、搜索、正式赛适配器。使用专用运行器，每次己方搜索（含必要的避禁扩线）前设置并记录
LabNearEqualCp：B 恒为 6；B3 在当前盘面双方车马炮合计 >4 时为 2，否则为 6。
≤2 枚时原有禁抽样规则仍生效，所有己方回合都要运行模型。按组别、实际门槛、完整历史、深度和线数隔离缓存。
逐手比对子力、推理及抽样资格；相同历史的首两线搜索（不计时间）必须相同，只有门槛排除的
3–6 cp 次选可以引起首次走法分叉。此实验验证门槛，不把各手分差相加当作胜率损失。

- 本机受限服务执行 ./run mid-review，从 52217580268 已本机复盘的原 ZIP 只读重建 64 条轨迹，
  连续两次己方首选 ≥40 cp 记建立，之后连续两次 ≤15 cp 记首次回落，杀棋分数单列。
  轨迹、逐局表和摘要在状态目录 cloud-v3/review-v2/。历史数据不参加打分。
- ./run mid-prepare 只取前 1800 局的固定快照。第 1001–1800 局 train 中的非和棋按
  fingerprint([166,'mid-v3',整谱哈希]) 排序；排除前 1000 局的开局（前 12 半回合）及第 7 回合相同
  盘面，包含镜像及转置。候选间也去重。取每色最先合格的 16 局，红黑交替固定两批。检查历史合法、
  未终局且接管方无警告，不按评分、模型选着或对局结果筛题。上传内容仅含匿名起点和 4 条已公开的
  v2 历史预检前缀及对照摘要；本轮不读取独立 300 局、不训练、不看正式赛和盲测。
- 本机命令串行，先确认服务空闲，无盲测预约；仅在本机受限命令期间临时归档 STOP，结束立即恢复。
  将 cloud-v3/prefixes-v3.json 作为 lab-inputs-v3 的唯一附件；分支推送仅预检 32 个起点和 4 个旧探针，
  用旧结果对照 B、对手，并检查 B3 的 2/3 cp 和 4/5 枚边界。预检通过后同一提交仅推送一次
  lab-mid-v3-32 标签。受限 Actions 服务 1 核，1.5 GiB，禁交换，与其他诊断共享互斥组。
- 第 7 回合原负方走（红前缀 12，黑 13）。原 B 和 B3 各从同一起点完整独立运行深度 17 双线，
  对手从第一手独立深度 14 单线。无首着干预或额外分析搜索。原 272 半回合上限和弱子例外不变。
  首批 16 对完成后，B3 净多赢 ≥1，零负、零长将长捉违规、无逐局新增未决、推理全覆盖且主动次选
  ≥2% 才运行第二批 16 对，第二批同门槛。未决不算和，单侧配对符号检验只作描述。两批均过且本机复盘
  成功只写 candidate.json，不能直接作为正式验收引擎。正式引擎仍需实现等价分阶段门槛并验证一致。
- 每 4 对封存，结果和中间工件保留 30 天。不得点 Re-run jobs。失败时仅允许核实最新 interrupted
  包、内层摘要、提交、无并行及无盲测预约后，以 lab-mid-v3-resume-失败运行号-内层tar.gz摘要
  恢复同一轮。已封存记录只读复算，缺口即停；无完整断点不得退回旧批次重跑。
- 云端结束后，在相同干净提交执行 python3 -B -m cloud.mid_v3 fetch RUN_ID，再使用原始语料和裁判
  ./run cloud-replay --mid-v3 RUN_ID 只读复盘。输出在状态目录 cloud-v3/RUN_ID/mid-v3/；
  以 Mid-v3 replay verified 为成功标记，工作流成功不代表策略通过。

## 阶段性关闭 LabTension · tension-v4

只在独立诊断分支运行，不改客户端、二进制、模型、对手、裁判或正式赛。三组同一起点：

| 组 | 双方车马炮合计 >4 / ≤4 时的次选门槛 | LabTension |
|---|---|---|
| B | 6 / 6 cp | 恒为 1 |
| B3 | 2 / 6 cp | 恒为 1 |
| B4 | 2 / 6 cp | 初始为 1，达到条件后本局恒为 0 |

己方搜索前，从已走历史重建棋盘。已走 ≥96 半回合、连续 ≥24 半回合未吃子，且两边**各自**
车马炮价值严格超过 1305（车 1305、马 720、炮 773），才触发 B4；不使用自然和棋时钟代替。
吃子不复位，新局复位。所有己方回合运行真人模型，剩余车马炮合计 ≤2 时不允许主动次选。
种子 166，己方深度 17 双线，官方 14 单线；沿用原避禁、弱子例外和 272 半回合上限。
不额外搜索。逐手验证有效门槛、开关回执和人类策略轨迹；B3/B4 触发前的搜索（除时间）及走法必须一致。

1. 本机空闲且无盲测预约时运行受限的 `./run tension-prepare`。核验本机已复盘的 v3 原 ZIP，
   排除前 1000 局和 v3 全部 32 起点（含未赛、镜像与转置）。只取冻结的第 1001–1800 局
   train 非和棋，按 `fingerprint([166,'tension-v4',整谱哈希])` 排序。第 7 回合原负方走，红前缀 12、
   黑 13，裁判检查前缀、终局和警告。每色取最先合格的 16 局，红黑交替，不按评分或触发机会筛选。
   v3 旧记录中 8/16 有触发机会（含 3/3 未决），只作机制回归，不参加本轮计分。
2. 仅发布 `cloud-v4/prefixes-v4.json` 到 `lab-inputs-v4`：32 个匿名前缀和旧记录的 4 个基线、
   4 个开关探针。推送 `tension-v4` 只预检。确认提交、计划、原 B/对手、触发前后、吃子锁存、
   新局复位及资源限制后，同提交仅推送一次 `lab-tension-v4-32`。与其他诊断共享互斥组，
   单核串行，内存软限 1 GiB、硬限 1.5 GiB、禁交换。本机保留 STOP，不同时推进。
3. 两批各 16 个起点，每起点 B、B3、B4 各 1 盘，最多 96 盘。每批 B4 比 B 至少多赢 1 局，
   相对 B3 多赢或同胜且未决更少。B4 每局未决必须同时是 B、B3 的未决；零负、零长将长捉违规、
   真人推理全覆盖、主动次选占己方回合 ≥2%。首批失败就停。分别给出配对胜/非胜单侧精确符号检验，
   仅作描述。共同获胜速度、优势回落、重复和触发后分叉不参与门控。
4. 每 4 起点封存，保留 30 天。禁止 Re-run jobs。仅核验最新完整 interrupted 工件和原提交后，
   以 `lab-tension-v4-resume-失败运行号-内层tar.gz摘要` 从原断点恢复。逐盘只读重算，校验未封盘
   搜索前缀，不允许缺失缓存、跳过门控或回滚重赛。
5. 同一干净提交下 `python3 -B -m cloud.tension_v4 fetch RUN_ID`，再受限执行
   `./run cloud-replay --tension-v4 RUN_ID`。从原语料重建起点、核对 ZIP 并只读复盘。
   报告在 `cloud-v4/RUN_ID/tension-v4/report.md`，外层 audit.log 要有 `Tension-v4 replay verified`。
   两批均过且本机验证成功才写 candidate.json，不启动训练、正式百局或盲测。

## v5 优势兑现诊断（仅本机旧缓存）

在独立工作树执行 `./run conversion-review`。先确认用户服务空闲、没有盲测预约；按前述方式仅在本次受限命令
期间临时移走 STOP，退出后立即恢复。无需安装新引擎，也不访问网络、语料库、正式赛或盲测对局。

- 只认本机原裁判复盘成功的 v3（52233259663）、v4（52245289000）两个原始 ZIP。校验回执、包摘要、
  本地成功日志及逐盘结果。临时解包后以只读方式按实际顺序重建双方搜索，包括扩线和弱子例外评分。
  缓存缺失即失败，不回退到真实搜索。未比赛的第二批只检查起点隔离，不计分。
- 复用原先连续两次 ≥40 cp 建立、≤15 cp 回落的定义。正值 mate +N 单独比较剩余己方手数；
  预测应手取实际走出的候选线。去重时要求起点、截至应手的全部走法及预期应手均相同。
- 状态目录 cloud-v5/review-v3-v4/ 下的 trajectories.json、summary.json、report.md 分别是逐手轨迹、
  指标与中文报告。verified.json 封存三份文件的 SHA-256。重跑会重新从 ZIP 还原并比对，不覆盖已封存的差异。
  成功标记为 Conversion-v5 review verified。报告中的 B5 只检查原 B 何时首次满足条件，不模拟之后的走法，
  也不触发新对局。
