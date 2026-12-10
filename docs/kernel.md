# AgentGo Kernel

## 理念与边界

AgentGo 是一个 message-native 的 Agent Loop 内核。应用持有 `AgentMessage`，消息只在模型调用边界
投影为 `Message`；Loop、ContextManager、Event 与持久化都围绕应用消息工作。内核保持克制，不内建
代码评审、资料检索等业务流程，也不替应用决定什么信息重要、什么工具调用有效。

一个 Agent Loop 的效果主要由三类可演进要素共同决定：

1. **Prompt / Context**：初始信息、运行中累积的信息及其组织、压缩和复用方式；
2. **Tool surface**：工具集合、名称、描述、参数 schema 与返回协议；
3. **Execution mechanism**：终止、重试、compaction、steering、follow-up、预算等运行策略。

AgentGo 原生支持**轨迹驱动的 Loop 优化**：Event stream 记录实际执行事实，Evaluator 在内核之外解释
轨迹，再把结论反馈给 Prompt、Tool surface 或 Execution mechanism。内核负责让事实稳定、可关联，
不负责给出具体优化答案。

## AgentMessage 与 Artifact

Agent Loop 会接收文件、工具结果等材料，并在运行中产生和更新材料。消息记录对话中的发生顺序，
`Artifact` 表达具有独立身份的应用数据，既可保存中间或最终产物，也可维护其他业务数据；它与消息是并列概念。应用可以扩展具体 Artifact 类型，一个材料可以
关联多条消息，一条消息也可以涉及多个材料，材料还可以独立于消息存在。

`ArtifactManager` 提供 CRUD，保证一个 Manager 内 ID 唯一。ID 与 Kind 的含义、材料内容及消息关联
归业务所有。AgentGo 创建并持有 Manager，通过各扩展点的 `Artifacts` 字段提供能力。扩展实现使用
本次调用提供的能力，不自行创建或缓存 Manager，因此同一个 Project 可以复用于不同 Agent。
内存实现支持并发访问；业务对象不深拷贝，共享内容应通过替换或由应用同步更新。

同一 Agent 的连续 Run 共用材料；turn 推进、重试、消息替换和 compaction 不会隐式删除材料。
`Reset` 结束旧会话状态，会清理消息、队列、材料与运行进度，同时保留配置。
`AgentState.Artifacts` 保存材料值，随 Snapshot 编码和恢复，具体类型由应用注册到 codec；整个
Snapshot 替换同时替换消息与材料。宿主决定存储位置及持久化时机。
裸 AgentLoop 根据 InitialState 建立独立 Manager，并通过状态事件交付材料值；新建 Agent 和子 Loop
默认隔离，即使调用方复用标准 context.Context，也不会继承父级材料管理器。

初始化输入仍是 AgentMessage 列表。stateful Agent 先通过 `SnapshotLoader` 加载基线，再向
`BeforeRun` 提供恢复后的 Snapshot、新增 Input 与独立的材料准备态。Hook 只返回错误，CRUD 始终
针对这同一份恢复基线；该 Hook 每次准备 Run 执行一次，不随模型重试或 turn 推进重复执行。
准备成功后一次性提交消息、队列与材料，运行中的扩展点共用该材料集合；失败则丢弃准备态。
准备期间 `State()` / `Snapshot()` 仍只观察已接受的状态。业务材料对象保持共享，不回滚原地修改，
需要拒绝时保留内容的业务应通过替换值更新材料。
裸 AgentLoop 调用方可通过 InitialState 提供材料值，或在 BeforeTurn 等扩展点登记初始消息中的材料。

Run / Turn Hook、Model / Tool Middleware 通过具名的 `Artifacts` 字段访问所属运行时的能力。
Project 接收只读的 `ProjectInput`。Compactor 接收 `CompactInput`，其中包括已接受的历史和独立的材料准备态。
标准 context.Context 保留取消、超时与内部调用链传播职责，业务无需通过隐式 key 查找 Manager。

业务 Project 结合输入消息和 ArtifactManager 构造请求视图。登记信息使业务能够实现内容去重、
引用、摘要等策略；AgentGo 不替业务决定哪些材料应该进入 prompt。供本次转换使用的材料必须在
Project 执行前登记，位于转换之后的 ModelMiddleware 更新只能影响后续转换。

材料库存与模型可见内容是不同事实：删除材料不会删除历史消息，更新材料也不会改写过去的模型请求。
去重等覆盖状态应根据每次请求的实际消息重新计算，避免 compaction 删除早先的内容后只剩悬空引用。
Project 基于完整消息与材料状态构造确定的请求视图，并保留 Raw 和工具调用配对。
`ContextItem` 则继续描述实际投影出的信息，由业务决定是否将 Artifact 映射为该观测协议。

## 可编码状态与执行边界

一次 stateful Agent Run 包含一次 AgentLoop 调用，Loop 包含多个 turn，一个 turn 包含一次逻辑模型调用
以及零到多个工具调用。stateful `Agent` 在 Loop 外层通过 `BeforeRun` / `AfterRun` 提供 Run 生命周期边界；
Loop 内只保留 `BeforeTurn` / `AfterTurn`，具体模型和工具调用使用 middleware。裸 `AgentLoop` 不拥有
Run hook，避免同一个名字在 wrapper 与 Loop 两层表达不同语义。

`AgentState` 是 Loop 自己拥有的状态。它在完整 turn 结束后包含消息、usage、计数以及已经决定的下一步
内部 continuation；model、tool、hook、流式 partial message 和进程内 context 不属于其可编码投影。
stateful `Agent` 在 Loop 之外还持有 steering / follow-up queue：输入一旦被 Agent 接受、尚未被 Loop 消费，
就属于 `AgentSnapshot` 的一部分。因此 `AgentSnapshot` 是 `AgentState` 与这两个 queue 在同一临界区内形成
的时点聚合，而不是新的运行时 owner，也不改变 `AgentState` 的 Loop 边界。

`codec` 包提供通用的 tagged value、稳定类型身份与 JSON 编解码；`AgentState`、`AgentSnapshot` 通过字段
tag 声明自己的 portable projection，应用再注册自定义消息和材料类型。使用 context 包的压缩策略时，
将 `context.CodecOptions()` 加入 `agentgo.NewCodec`，统一注册摘要、投影和 usage 失效包装；
当前表示、嵌套原始消息与失效状态一起恢复，避免恢复后重新展开内容或使用旧的 token 校准。

`AfterTurn` 的 State 与 `AfterRun` 的 Snapshot 都是进入回调时的观察值。Hook 可以继续维护材料，
运行时在 Hook 返回后重新捕获状态：`EventTurnEnd.State` 包含该 turn 的 Hook 写入，终态 listener
收到的 State 和此时的 `Agent.Snapshot()` 包含 AfterRun 写入。保存 Hook 入口 Snapshot 只保存入口状态；
需要保存包含收尾写入的最终状态时，应在终态 listener 中读取 Snapshot。
恢复 adapter 通过 `WithSnapshotLoader` 在初始化之前加载完整 Snapshot；装载错误会拒绝本次 Run，
后续 `Continue` 可以重试。`AfterRun` 在 Loop 完全结束、最终状态已经投影后执行，并先于终态 listener。
`SetSnapshot` 只保留为低层状态操作，不是正常恢复流程必需的用户编排步骤。进入 AgentGo 之前的 durable
inbox 仍由宿主负责，Snapshot 只承诺覆盖 Agent 已经接受的输入。

编码能力本身不决定数据保存在哪里、何时传输或者如何重新执行。宿主可以把编码结果用于持久化、进程
交接或未来 RPC，并在装载状态后重新绑定执行依赖。

模型、工具与压缩等昂贵或具有外部作用的动作共享轻量 `Execution` 坐标。`ID` 在一次 Run 内标识逻辑
执行，重试保持 `ID` 不变并递增 `Attempt`；`ParentID` 表达 summary model execution 与 compaction 等
必要的父子关系。`ModelExecution`、`ToolExecution` 是带具体输入的类型化边界，Middleware 与 Event 使用
同一坐标，避免宿主从事件顺序猜测关联。`ToolCall` 仍是模型协议中的工具请求，`Execution` 不替代它。

Execution 只表达 AgentGo 内部执行事实，不承诺跨 Run 全局唯一，也不吸收 Ledger、Trace 或工作流模型。
宿主负责把它映射到持久化身份、复用已知结果或外部 provider request ID。由 AgentLoop 发起的 threshold /
overflow compaction 会自动建立坐标；直接调用 ContextManager 的宿主则拥有该调用的执行作用域。

## 扩展与生命周期事实

Hook、Middleware 和 Event 分别承担有明确边界的工作：Run hook 属于 stateful Agent 的装载与收尾，
Turn hook 负责准备输入和观察已提交的 turn，Middleware 包裹模型或工具执行，Event 输出发生过的事实。
观测适配器组合这些公开契约；内核不另设 telemetry 层，也不依赖特定时间线或 tracing SDK。

Middleware 按注册顺序由外向内执行，可修改请求、派生 context 或短路返回已知结果；每层最多调用一次
`next`。对话调用的重试由 Loop 管理，独立调用由宿主管理；工具可能有外部副作用，Middleware 不得隐式重复执行。派生 context
会传到 provider，以及工具的校验、预览、授权与实际调用；`ExecutionFromContext` 返回当前执行坐标。
Loop、summary 和独立模型工作统一通过显式 `ModelExecutor.Call` 执行，底层消费 `GenerateStream`，
返回最终结果并发布 `model_stream` 增量事实。只有对话调用将进度投影为 `message_start` / `message_update`；
summary 和工具内部模型输出不进入对话消息流。`WithModelExecutor` 或 `LoopConfig.ModelExecutor` 注入执行器，
`CompactInput.ModelExecutor` 传给 ContextManager；工具通过构造参数或闭包持有执行器。
Middleware 与 observer 属于执行器配置，不从 context 查找。context 仅携带取消、父执行坐标及内部 run 事件出口；
缺省 `ParentID` 从父执行继承。宿主提供 Execution ID 与 Attempt，无须创建 Loop 或手工构造生命周期事件。
直接调用 `ChatModel.Generate` / `GenerateStream` 是 provider 协议入口，不受执行管线管理。
嵌套调用必须在所属操作返回前完成；并发工具也可能并发进入
模型 Middleware，调用状态应保持局部。Middleware 返回错误会影响执行，观测写入失败由适配器自行
处理，不能伪装成业务执行失败。模型、ContextManager 方法和工具执行边界将 panic 转为失败结果。

| 事实 | 边界与解释 |
|------|------------|
| `turn_start` / `turn_end` | 用 `TurnIndex` 关联。准备、模型或提交失败仍结束已开始的 turn；此时 `Err` 非空、`State` 为空，不推进已完成轮数，也不调用 `AfterTurn`。完整提交的 turn 才携带可恢复的 `State`。 |
| `model_exec_start` / `model_exec_end` | 每次模型执行尝试，包含 Middleware 及其路由尝试；重试保持逻辑 ID，递增 Attempt。内部 summary 和工具中的模型调用也使用此路径。 |
| `tool_queued` → `tool_exec_start` / `tool_exec_end` | 区分调度等待与执行管线。执行管线包含 Middleware、参数校验、预览和授权；结束时的 `Disposition` 区分实际调用、前置拒绝、Middleware 短路和跳过。 |
| `tool_invoke_start` / `tool_invoke_end` | 仅覆盖 `Tool.Execute` / `ExecuteContent`，起始事件携带授权后实参。拒绝、短路和跳过不产生调用事件。 |
| `context_prepare_start` / `context_prepare_end` | 覆盖 `ContextManager.Compact`、`Project` 或 `RecoverOverflow`，包括不压缩、失败的情况；`ContextOperation` 区分方法。结束表示方法返回，后续提交成功与否仍由提交路径负责。 |
| `retry` 与 `retry_wait_start` / `retry_wait_end` | 前者报告重试计划；后者记录实际退避等待，包括取消提前结束。overflow recovery 本身不退避，不产生等待事件。 |

`AfterTurn` 是提交边界回调，不是 finally；它失败时已提交的 turn 仍有效，Run 随后报告错误。
`agent_end` 在 Loop 收尾和最终状态生成后记录，stateful Agent 的 `AfterRun` 在其后执行；该事件不能
用于推断外层 hook 的耗时。并发工具事件按实际发生顺序输出，消息历史仍按模型请求顺序提交。

Event 的 `Timestamp` 在源头、进入 channel 前记录，消费者不应以接收时间代替执行时间。并发事件的
到达顺序未必与时间戳排序一致；耗时必须按 Run + Execution ID + Attempt 和事件种类配对。事件区间包含
其间的流式输出与背压，不等同于 provider 服务端耗时。正常运行时 channel 使用背压；取消后维持既有的
best-effort 投递，消费者需持续 drain，不能把缺失结束事件解释成成功，也不能假定所有结束事件必达。

## 局部 Session 与外部观测

可选的 `session` 包消费同一 Event stream，记录一个逻辑会话的模型请求/响应、工具输入/结果、
已提交消息、上下文变化及终态。一个 Session 可以包含顺序运行的多个 Run；并发独立 Loop 各自拥有
Session。Session ID + Run ID + Execution ID + Attempt 形成可供外部 timeline 引用的调用坐标。

`model_request` 在 middleware 之后、模型 executor 之前发布实际请求；短路调用没有 executor 请求。
`model_exec_end` 保留模型结果或错误，`tool_exec_end.ToolResult` 保留包括图片在内的完整工具结果。
工具请求参数与授权后的实际调用参数仍分别来自 `tool_exec_start` 和 `tool_invoke_start`。

Session 只负责局部记录，不知道 Unit、Review、质量判定或全局调度。外部 timeline 持有全局动作关系
和时间信息，通过引用读取 Session 内容。没有 timeline 依赖，也不需要恢复整个业务流程才能分析记录。
Session 不自动将 State 或流式 partial snapshot 写入文件；宿主可显式保存 checkpoint，日志和恢复状态
保持不同语义。文件协议、接入和失败边界见 [Session](session.md)。

## 模型调用、截断与思考设置

Model 返回执行事实：`StopReasonLength` 表示输出达到上限，部分正文、思考内容和 Usage 仍应保留。
它不是网络错误，也不自动说明业务任务完成。流式与非流式适配必须保持相同的停止原因和用量语义。

当截断响应没有已完成的工具调用时，Loop 丢弃不完整工具参数，并在同一 Run 内尝试有界续写。
`LoopConfig.MaxLengthRecoveries` 为 nil 时维持 3 次默认恢复；显式 0（或负数）禁用恢复。
stateful Agent 使用 `WithMaxLengthRecoveries(n)`。每次恢复继续受原 context deadline 和 MaxTurns
限制，计入 `RunProgress.LengthRecoveries`，装载运行状态后也不重新获得恢复额度。
恢复禁用或额度耗尽后，以 `EndReasonLength` 结束，同时报告运行级 `ErrOutputTruncated`，便于只消费
错误的调用方识别未完成；单次 Model 调用仍保留正常的部分响应。该终态不进入普通 stop / StopGuard 路径；已经完成的
工具调用仍按工具执行契约处理。宿主应识别新增终态，不能只把 error/aborted 以外的结果当作成功。

`model_response` 的 `LengthRecovery` 记录已安排的恢复次数、配置上限和本次是否将恢复；
`RunSummary.LengthRecoveries` 提供终态汇总。终态决定在 `RunProgress.EndReason` 中保留，恢复最终 turn checkpoint 不会把 length 改成 stop。
恢复次数是已安排的 continuation 数；若 MaxTurns
或取消阻止下一次调用，已安排不代表已执行。宿主按 Execution 事件统计实际模型调用。

思考控制沿用 `WithThinking`、`ThinkingLevel` 和 `ModelMiddleware`。`auto`/空值不指定覆盖；
`off`（兼容 `none`）明确关闭。显式调用设置覆盖 model-level Extra 中对应的 raw thinking 默认字段，
不修改共享 Model；模型特有的 effort 映射和支持性校验由 Provider/litellm 负责。预算可以单独开启
思考，但不能与 off 同时设置；不支持的参数必须返回错误，不得被静默忽略。

`model_exec_start.ModelCall` 是 middleware 前的调用意图；`model_exec_end.ModelCall` 是实际交给
ChatModel 的配置摘要，middleware 未 dispatch 时为 nil。LiteLLM 适配器在响应 metadata 的
`model_request_settings` 中记录补齐输出上限后的 provider-neutral 请求值。两者都只记录
thinking level、thinking budget 与 max tokens，不记录凭据或原始 ProviderOptions。Session JSONL 同时保留调用设置和截断恢复决定。这些字段不是
供应商内部实际生效档位的回显，不能用它们推断服务端的别名映射。

`ModelExecution.Request.Config` 是一次调用的唯一配置来源。CallOption 只用于构造配置及适配
ChatModel 协议，执行中不保留另一份 options。Middleware 修改 Config 后，`model_request` 记录完整
配置快照，包括 temperature、structured output、tool choice 和缓存提示；APIKey 在内存事件及 JSON
中均被排除。可变配置值被快照隔离，模型默认值仍归 provider 所有。

失败调用的 `ModelResult.Message` 与 `model_exec_end.Message` 保留已收到的文本、推理、工具内容、
ProviderState 和 usage。异常中携带的 PartialStreamError 也归一到该响应出口。只有成功返回的响应
可以继续进入 Loop 提交及工具执行；记录失败响应不代表接受它，也不触发 checkpoint。

`proxy.StreamFn` 的 `LLMRequest.Config` 携带解析后的调用选项，远端实现需要读取并应用；旧实现忽略
该字段不会自动获得 effort 控制。APIKey 只供本地 callback 使用，JSON 不传输该字段。

`Usage.Reasoning` 记录 Provider 报告的推理 token，是 Output 的分项，不再次累加到 TotalTokens
或费用。0 可能代表供应商未报告，不能仅凭该值判断没有思考；适配层不按文本长度估算。

## ContextItem 与 ContextDemand

`ContextItem` 描述模型调用前的实际 Context 中存在哪些可识别信息；`ContextDemand` 描述轨迹暴露了
对哪些信息的需求。两者共享 `ContextKey`：

```text
ContextKey(kind, identity)
    ├─ ContextItem(representation, reason, ref)
    └─ ContextDemand(signal)
```

- `kind`、`identity`、`representation`、`reason`、`signal` 都是应用定义的开放标签；
- AgentGo 不比较 representation 的高低，也不解释 signal 的业务含义；
- 一个 `AgentMessage` 可以通过 `ContextItemProvider` 暴露零到多个 Item；
- 显式需求可以通过 `ContextDemandProvider` 暴露，从原始模型或工具事件推导需求则由 Evaluator 完成；
- Context 中存在但没有后续 Demand 的 Item 不能在单条轨迹中直接判为浪费，因为它可能已经避免了一次
  工具调用；这类收益需要通过固定语料或 A/B 对照判断。

在每次模型调用前，Loop 对 请求最终采用的 `AgentMessage` 收集 Item，并发出
`context_projected` 事件。因此轨迹记录的是模型**实际看到的 Context 表示**，而不是压缩前的原始输入。

## 轨迹反馈流程

```text
AgentMessage / Tool / Mechanism policy
                │
                ▼
        Agent Loop execution
                │
                ▼
Event trajectory：model / tool / context / compaction / completion
                │
                ▼
Evaluator：ContextItem × ContextDemand + 其它轨迹算子
                │
                ▼
改进 Prompt、Tool surface 或 Execution mechanism
                │
                └──────── 下一批轨迹验证 ────────┘
```

例如，应用可以把文件的完整源码、outline 和路径引用表达为同一个 `ContextKey` 的不同
representation，再从读取、搜索或结论引用中推导 `ContextDemand`。Evaluator 能据此发现某类信息是否
经常在运行中被重新获取，并反向调整 Initial Context；AgentGo 只提供统一身份、投影事件和完整工具轨迹。

## 关键设计

### 轨迹是事实，不是结论

Event 只记录发生了什么：投影了哪些 Context Item、调用了什么工具、是否压缩、为何结束。诸如“重复
读取”“缺少上下文”“工具 schema 不清晰”属于 Evaluator 的判断，不能固化进 Loop。

### 领域语义留在应用层

AgentGo 可以逐步增加支持轨迹分析的稳定事件和协议，但不吸收应用的 Demand 提取器、评分阈值或
优化策略。不同应用可以共享同一套 Context 协议，同时对相同轨迹作出不同解释。

### 优化必须可验证

单条轨迹适合发现需求信号和执行异常；Prompt token、工具轮次、完成率与结果质量的整体变化，需要在
固定数据集或可比较流量上验证。轨迹驱动不是“看到一次调用就预加载所有内容”，而是让每次策略调整
都有可追溯的证据与后续验证。应追求的不是极高的 cache，而是合理的 cache；高命中率可能只是长期
携带了庞大但低价值的上下文，仍需结合单位任务成本与结果质量判断。

### 上下文 token 校准

上下文占用需要计入最新 assistant 输出（包括工具参数）及其后的消息。该次响应的 input usage
只测量生成输出前的 prompt；不能直接加 output usage，因为它可能包含不会重放的 reasoning。
压缩或重写后的模型视图不能继续使用旧 prompt 的 usage 校准：ContextEngine 在接受压缩结果时
使其失效，应用在引擎外自行重写时调用 `context.InvalidateUsage`。Raw 消息仍保留原始 usage，
供计费统计、持久化和诊断使用。这套估算衡量上下文占用，不代表累计消耗预算。

## 请求视图转换与基线压缩

每个逻辑模型调用先运行可选的 `Project`，构造含 system blocks、工具 schema 和消息的请求。Loop 用这个请求的输入 token 估算值判断 `CompactAt`。低于阈值直接发送已构造的请求。接受压缩候选或收到新的 steering 后重新构造。Project 应当无副作用，同一输入可重复计算。`context_projected` 描述交给模型执行器的视图，middleware 之后的实际请求以 `model_request` 为准。

`WithCompactor(at, policy)` 配置阈值和策略。策略返回原始历史的半开区间 `[Start, End)` 与替换消息，nil 表示没有适合的区间。Loop 校验 tool call 和 result 配对，并将消息与材料作为一次提交。阈值为零时仍可在 provider overflow 后尝试一次恢复。宿主可以传 `CompactReasonManual` 显式调用策略，并在自己的提交边界接受候选。

默认摘要按 token 为近期消息留出空间，切点落在单条长任务内时保留任务原文和完整工具组。已有 checkpoint 与固定 system 前缀保持稳定。生成新 checkpoint 可以复用主请求的 system、tools 和历史前缀。投影省略了源内容，或者共享前缀请求 overflow、返回工具调用或缺少完整摘要时，使用选中区间的原始材料生成独立摘要。生成失败则保留已接受的历史。

成功的材料 CRUD 即使没有改写消息，也需要接受；未发生材料 CRUD 且消息未改写则不提交。
材料对象仍共享，准备态只隔离 CRUD，应通过替换值更新内容。宿主文件的失败清理由宿主负责。
直接调用 ContextEngine 的宿主自行负责准备态和接受边界，并在接受后调用 Sync。

ContextEngine 的压缩回调报告候选，Committed 为 false；Loop 只在接受后发布已提交的 context_compacted。
Sync 记录已接受的基线；预算投影不发布可见性事件，异步事件消费不反向更新引擎基线。
普通模型重试使用已接受的基线重新转换请求，不重复压缩。provider overflow 单独触发一次恢复并重试，
提交型恢复更新基线，非提交型恢复只提供重试视图；同一逻辑调用保持 Execution ID，Attempt 递增。
摘要内部模型调用经过显式 ModelExecutor.Call 和模型 Middleware，使用同一材料准备态，不递归进入会话准备流程。

### 软阈值与硬输入限制

- `MaxInputTokens` 为对话请求设置估算输入上限。调用方先为输出和模型的安全余量留空间。由 Router 选择模型时使用所有可选路由均支持的上限。Loop 在模型 Middleware 之后校验每次实际发送，超限请求不发布 `model_request`。本地拒绝通过 `ContextBudgetError` 传递，可用 `errors.Is(err, ErrContextBudgetExceeded)` 识别。
- 可选 `BackgroundCompaction` 在达到 `CompactAt` 时准备一个 checkpoint。宿主持有 Session 的 context，可在连续的 Loop Run 之间复用该句柄。后台只读已接受的历史和材料。Compactor、Project 和辅助模型执行策略需要支持与主请求并发。
- Loop 在请求边界校验并提交已就绪的候选。已追加的消息保留。原始基线或已有材料变更时丢弃候选。硬线拒绝后优先使用已就绪候选，必要时取消在途候选并尝试一次同步恢复。恢复后的实际请求也执行同样的校验。
- `context_prepare_start` 和 `context_prepare_end` 用 `background_compact` 标识后台候选的启动和消费，可能出现在连续的两次 Run 中。候选消费时报告失败或已失效的原因。`context_compacted` 表示实际提交。

### Turn 配置与流式事件

Stateful Agent 在 `BeforeTurn` 返回后统一读取 model、tools、system prompt/blocks、thinking 和
prompt cache key。该配置覆盖本 turn 的模型重试和工具执行；执行期间的 setter 更新留给下一 turn。
因此模型看到的工具定义与随后调用的工具实例一致，`BeforeTurn` 中的 setter 更新则直接用于本 turn。
裸 `AgentLoop` 使用调用方传入的固定配置。ContextManager 和模型对象内部的可变策略仍由其各自契约管理。

流式事件发布后，其消息内容保持稳定，消费者可在后续生成期间读取或保留它。内置 llm/proxy adapter
在发送前复制可变的消息字段；Metadata 的不透明值视为只读，后续变化通过替换条目表达。
事件消费者也应只读使用 payload，避免影响其他订阅者。
