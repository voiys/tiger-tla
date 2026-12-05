---- MODULE Pipeline36 ----
EXTENDS Naturals, FiniteSets

(*
  Generic 36-variable finite-domain CI/CD release pipeline + canary rollout + worker queue model.
  Exercises:
    - >32 state variables (tests UNCHANGED <<35 vars>> handling beyond 32-bit bitmasks)
    - 12 safety invariants + TypeOK
    - 3 weak-fairness liveness properties (~>)
    - Fenced build attempts, artifact signing, canary health checks, rollback, and job queue draining.
*)

VARIABLES
    pipelineState,      \* "idle" | "building" | "staging" | "live" | "rolled_back"
    buildAttempt,       \* 0..2
    buildInFlight,      \* SUBSET {1, 2}
    buildResult,        \* "none" | "running" | "failed" | "passed"
    artifactVer,        \* 0..2
    artifactSigned,     \* BOOLEAN
    sbomVerified,       \* BOOLEAN
    secScanPassed,      \* BOOLEAN
    stagedVer,          \* 0..2
    approvedVer,        \* 0..2
    liveVer,            \* 0..2
    canaryState,        \* "none" | "warming" | "healthy" | "degraded"
    canaryTraffic,      \* 0..2 (0%, 25%, 100%)
    healthChecksOk,     \* BOOLEAN
    rollbackPending,    \* BOOLEAN
    rollbackReason,     \* "none" | "health" | "manual"
    lockHeld,           \* BOOLEAN
    lockEpoch,          \* 0..2
    queueDepth,         \* 0..2
    workerBusy,         \* BOOLEAN
    workerEpoch,        \* 0..2
    metricsFlushed,     \* BOOLEAN
    auditLogged,        \* BOOLEAN
    alertActive,        \* BOOLEAN
    draining,           \* BOOLEAN
    regionA,            \* "idle" | "syncing" | "live"
    regionB,            \* "idle" | "syncing" | "live"
    cacheWarm,          \* BOOLEAN
    schemaMigrated,     \* BOOLEAN
    featureFlagOn,      \* BOOLEAN
    rateLimitTight,     \* BOOLEAN
    budgetSpent,        \* 0..3 (tracks bounded post-live job enqueues)
    quotaExceeded,      \* BOOLEAN
    notifyQueued,       \* BOOLEAN
    notifySent,         \* BOOLEAN
    terminalDone        \* BOOLEAN

vars == <<
    pipelineState, buildAttempt, buildInFlight, buildResult,
    artifactVer, artifactSigned, sbomVerified, secScanPassed,
    stagedVer, approvedVer, liveVer, canaryState,
    canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
    lockHeld, lockEpoch, queueDepth, workerBusy,
    workerEpoch, metricsFlushed, auditLogged, alertActive,
    draining, regionA, regionB, cacheWarm,
    schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
    quotaExceeded, notifyQueued, notifySent, terminalDone
>>

Init ==
    /\ pipelineState = "idle"
    /\ buildAttempt = 0
    /\ buildInFlight = {}
    /\ buildResult = "none"
    /\ artifactVer = 0
    /\ artifactSigned = FALSE
    /\ sbomVerified = FALSE
    /\ secScanPassed = FALSE
    /\ stagedVer = 0
    /\ approvedVer = 0
    /\ liveVer = 0
    /\ canaryState = "none"
    /\ canaryTraffic = 0
    /\ healthChecksOk = FALSE
    /\ rollbackPending = FALSE
    /\ rollbackReason = "none"
    /\ lockHeld = FALSE
    /\ lockEpoch = 0
    /\ queueDepth = 0
    /\ workerBusy = FALSE
    /\ workerEpoch = 0
    /\ metricsFlushed = FALSE
    /\ auditLogged = FALSE
    /\ alertActive = FALSE
    /\ draining = FALSE
    /\ regionA = "idle"
    /\ regionB = "idle"
    /\ cacheWarm = FALSE
    /\ schemaMigrated = FALSE
    /\ featureFlagOn = FALSE
    /\ rateLimitTight = FALSE
    /\ budgetSpent = 0
    /\ quotaExceeded = FALSE
    /\ notifyQueued = FALSE
    /\ notifySent = FALSE
    /\ terminalDone = FALSE

StartBuild ==
    /\ pipelineState = "idle"
    /\ buildAttempt = 0
    /\ pipelineState' = "building"
    /\ buildAttempt' = 1
    /\ buildInFlight' = {1}
    /\ buildResult' = "running"
    /\ lockHeld' = TRUE
    /\ lockEpoch' = 1
    /\ UNCHANGED <<
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

RetryBuild ==
    /\ pipelineState = "building"
    /\ buildAttempt \in {1, 2}
    /\ buildResult \in {"running", "failed"}
    /\ artifactVer = 0
    /\ buildAttempt' = buildAttempt + 1
    /\ buildInFlight' = buildInFlight \cup {buildAttempt + 1}
    /\ buildResult' = "running"
    /\ lockEpoch' = buildAttempt + 1
    /\ UNCHANGED <<
        pipelineState, artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

FinishBuildFail(a) ==
    /\ a \in buildInFlight
    /\ buildInFlight' = buildInFlight \ {a}
    /\ IF pipelineState = "building" /\ a = buildAttempt /\ buildResult = "running" /\ artifactVer = 0
       THEN buildResult' = "failed"
       ELSE UNCHANGED buildResult
    /\ UNCHANGED <<
        pipelineState, buildAttempt, artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

FinishBuildPass(a) ==
    /\ a \in buildInFlight
    /\ buildInFlight' = buildInFlight \ {a}
    /\ IF pipelineState = "building" /\ a = buildAttempt /\ buildResult = "running" /\ artifactVer = 0
       THEN /\ buildResult' = "passed"
            /\ artifactVer' = a
       ELSE UNCHANGED <<buildResult, artifactVer>>
    /\ UNCHANGED <<
        pipelineState, buildAttempt, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

VerifyAndSignArtifact ==
    /\ pipelineState = "building"
    /\ buildResult = "passed"
    /\ artifactVer > 0
    /\ ~artifactSigned
    /\ artifactSigned' = TRUE
    /\ sbomVerified' = TRUE
    /\ secScanPassed' = TRUE
    /\ pipelineState' = "staging"
    /\ stagedVer' = artifactVer
    /\ UNCHANGED <<
        buildAttempt, buildInFlight, buildResult, artifactVer,
        approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

ApproveRelease ==
    /\ pipelineState = "staging"
    /\ stagedVer > 0
    /\ artifactSigned /\ sbomVerified /\ secScanPassed
    /\ approvedVer # stagedVer
    /\ approvedVer' = stagedVer
    /\ schemaMigrated' = TRUE
    /\ auditLogged' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, alertActive,
        draining, regionA, regionB, cacheWarm,
        featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

StartCanary ==
    /\ pipelineState = "staging"
    /\ approvedVer = stagedVer /\ approvedVer > 0
    /\ schemaMigrated
    /\ canaryState = "none"
    /\ canaryState' = "warming"
    /\ canaryTraffic' = 1
    /\ regionA' = "syncing"
    /\ cacheWarm' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer,
        healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionB, schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

CanaryHealthy ==
    /\ pipelineState = "staging"
    /\ canaryState = "warming"
    /\ canaryState' = "healthy"
    /\ healthChecksOk' = TRUE
    /\ regionA' = "live"
    /\ regionB' = "syncing"
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer,
        canaryTraffic, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, cacheWarm, schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

CanaryDegrade ==
    /\ pipelineState = "staging"
    /\ canaryState = "warming"
    /\ canaryState' = "degraded"
    /\ healthChecksOk' = FALSE
    /\ rollbackPending' = TRUE
    /\ rollbackReason' = "health"
    /\ alertActive' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer,
        canaryTraffic, lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

PromoteToLive ==
    /\ pipelineState = "staging"
    /\ canaryState = "healthy"
    /\ healthChecksOk
    /\ approvedVer = stagedVer /\ approvedVer > 0
    /\ ~rollbackPending
    /\ pipelineState' = "live"
    /\ liveVer' = approvedVer
    /\ canaryTraffic' = 2
    /\ regionB' = "live"
    /\ featureFlagOn' = TRUE
    /\ lockHeld' = FALSE
    /\ notifyQueued' = TRUE
    /\ queueDepth' = IF queueDepth < 2 THEN queueDepth + 1 ELSE queueDepth
    /\ UNCHANGED <<
        buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, canaryState,
        healthChecksOk, rollbackPending, rollbackReason,
        lockEpoch, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, cacheWarm,
        schemaMigrated, rateLimitTight, budgetSpent,
        quotaExceeded, notifySent, terminalDone
        >>

TriggerManualRollback ==
    /\ pipelineState = "live"
    /\ ~rollbackPending
    /\ rollbackPending' = TRUE
    /\ rollbackReason' = "manual"
    /\ draining' = TRUE
    /\ alertActive' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch,
        metricsFlushed, auditLogged, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

ExecuteRollback ==
    /\ rollbackPending
    /\ pipelineState \in {"staging", "live"}
    /\ pipelineState' = "rolled_back"
    /\ liveVer' = 0
    /\ canaryTraffic' = 0
    /\ regionA' = "idle"
    /\ regionB' = "idle"
    /\ featureFlagOn' = FALSE
    /\ rollbackPending' = FALSE
    /\ draining' = FALSE
    /\ lockHeld' = FALSE
    /\ alertActive' = FALSE
    /\ notifyQueued' = TRUE
    /\ UNCHANGED <<
        buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, canaryState,
        healthChecksOk, rollbackReason, lockEpoch, queueDepth, workerBusy, workerEpoch,
        metricsFlushed, auditLogged, cacheWarm,
        schemaMigrated, rateLimitTight, budgetSpent,
        quotaExceeded, notifySent, terminalDone
        >>

EnqueuePostLiveJob ==
    /\ pipelineState = "live"
    /\ ~rollbackPending
    /\ queueDepth < 2
    /\ budgetSpent < 3
    /\ queueDepth' = queueDepth + 1
    /\ budgetSpent' = budgetSpent + 1
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

StartWorkerJob ==
    /\ queueDepth > 0
    /\ ~workerBusy
    /\ workerBusy' = TRUE
    /\ workerEpoch' = lockEpoch
    /\ queueDepth' = queueDepth - 1
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

FinishWorkerJob ==
    /\ workerBusy
    /\ workerBusy' = FALSE
    /\ metricsFlushed' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerEpoch, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

DeliverNotification ==
    /\ notifyQueued
    /\ notifyQueued' = FALSE
    /\ notifySent' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, terminalDone
        >>

ToggleRateLimit ==
    /\ pipelineState \in {"building", "staging", "live"}
    /\ ~rateLimitTight
    /\ rateLimitTight' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

WarmCacheEarly ==
    /\ pipelineState \in {"building", "staging"}
    /\ ~cacheWarm
    /\ cacheWarm' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

ToggleAlert ==
    /\ pipelineState \in {"building", "staging", "live"}
    /\ ~rollbackPending
    /\ alertActive' = ~alertActive
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

FlushMetrics ==
    /\ pipelineState \in {"staging", "live"}
    /\ ~metricsFlushed
    /\ metricsFlushed' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent, terminalDone
        >>

TerminalStutter ==
    /\ buildInFlight = {}
    /\ ~rollbackPending
    /\ queueDepth = 0
    /\ ~workerBusy
    /\ ~notifyQueued
    /\ (pipelineState \in {"live", "rolled_back"} \/ (pipelineState = "building" /\ buildResult = "failed" /\ buildAttempt = 3))
    /\ terminalDone' = TRUE
    /\ UNCHANGED <<
        pipelineState, buildAttempt, buildInFlight, buildResult,
        artifactVer, artifactSigned, sbomVerified, secScanPassed,
        stagedVer, approvedVer, liveVer, canaryState,
        canaryTraffic, healthChecksOk, rollbackPending, rollbackReason,
        lockHeld, lockEpoch, queueDepth, workerBusy, workerEpoch, metricsFlushed, auditLogged, alertActive,
        draining, regionA, regionB, cacheWarm,
        schemaMigrated, featureFlagOn, rateLimitTight, budgetSpent,
        quotaExceeded, notifyQueued, notifySent
        >>

Next ==
    \/ StartBuild
    \/ RetryBuild
    \/ \E a \in buildInFlight : FinishBuildFail(a)
    \/ \E a \in buildInFlight : FinishBuildPass(a)
    \/ VerifyAndSignArtifact
    \/ ApproveRelease
    \/ StartCanary
    \/ CanaryHealthy
    \/ CanaryDegrade
    \/ PromoteToLive
    \/ TriggerManualRollback
    \/ ExecuteRollback
    \/ EnqueuePostLiveJob
    \/ StartWorkerJob
    \/ FinishWorkerJob
    \/ DeliverNotification
    \/ ToggleRateLimit
    \/ WarmCacheEarly
    \/ ToggleAlert
    \/ FlushMetrics
    \/ TerminalStutter

Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(ExecuteRollback)
    /\ WF_vars(StartWorkerJob)
    /\ WF_vars(FinishWorkerJob)
    /\ WF_vars(DeliverNotification)

\* ============================================================================
\* Safety Invariants (12 invariants)
\* ============================================================================

TypeOK ==
    /\ pipelineState \in {"idle", "building", "staging", "live", "rolled_back"}
    /\ buildAttempt \in 0..3
    /\ buildInFlight \subseteq {1, 2, 3}
    /\ buildResult \in {"none", "running", "failed", "passed"}
    /\ artifactVer \in 0..3
    /\ artifactSigned \in BOOLEAN
    /\ sbomVerified \in BOOLEAN
    /\ secScanPassed \in BOOLEAN
    /\ stagedVer \in 0..3
    /\ approvedVer \in 0..3
    /\ liveVer \in 0..3
    /\ canaryState \in {"none", "warming", "healthy", "degraded"}
    /\ canaryTraffic \in 0..2
    /\ healthChecksOk \in BOOLEAN
    /\ rollbackPending \in BOOLEAN
    /\ rollbackReason \in {"none", "health", "manual"}
    /\ lockHeld \in BOOLEAN
    /\ lockEpoch \in 0..3
    /\ queueDepth \in 0..2
    /\ workerBusy \in BOOLEAN
    /\ workerEpoch \in 0..3
    /\ metricsFlushed \in BOOLEAN
    /\ auditLogged \in BOOLEAN
    /\ alertActive \in BOOLEAN
    /\ draining \in BOOLEAN
    /\ regionA \in {"idle", "syncing", "live"}
    /\ regionB \in {"idle", "syncing", "live"}
    /\ cacheWarm \in BOOLEAN
    /\ schemaMigrated \in BOOLEAN
    /\ featureFlagOn \in BOOLEAN
    /\ rateLimitTight \in BOOLEAN
    /\ budgetSpent \in 0..3
    /\ quotaExceeded \in BOOLEAN
    /\ notifyQueued \in BOOLEAN
    /\ notifySent \in BOOLEAN
    /\ terminalDone \in BOOLEAN

LiveRequiresSignedApprovedArtifact ==
    pipelineState = "live" =>
        (liveVer > 0 /\ liveVer = approvedVer /\ liveVer = stagedVer /\ artifactSigned /\ sbomVerified /\ secScanPassed)

LiveRequiresSchemaMigration ==
    pipelineState = "live" => schemaMigrated

LiveRequiresBothRegions ==
    pipelineState = "live" => (regionA = "live" /\ regionB = "live" /\ canaryTraffic = 2)

RolledBackServesZeroTraffic ==
    pipelineState = "rolled_back" => (liveVer = 0 /\ canaryTraffic = 0 /\ ~featureFlagOn /\ regionA = "idle" /\ regionB = "idle")

CanaryRequiresApproval ==
    canaryState # "none" => (approvedVer > 0 /\ approvedVer = stagedVer /\ auditLogged)

ArtifactMatchesBuildAttempt ==
    artifactVer > 0 => (artifactVer = buildAttempt /\ buildResult = "passed")

LockReleasedWhenTerminal ==
    pipelineState \in {"live", "rolled_back"} => ~lockHeld

FeatureFlagOnlyWhenLive ==
    featureFlagOn => pipelineState = "live"

BudgetBounded ==
    budgetSpent <= 3 /\ ~quotaExceeded

WorkerEpochValid ==
    workerBusy => workerEpoch <= lockEpoch

AuditLoggedBeforeTraffic ==
    canaryTraffic > 0 => auditLogged

\* ============================================================================
\* Liveness Properties (3 properties)
\* ============================================================================

RollbackEventuallyCompletes ==
    [](rollbackPending ~> pipelineState = "rolled_back")

QueueEventuallyDrains ==
    []((queueDepth > 0 \/ workerBusy) ~> (queueDepth = 0 /\ ~workerBusy))

NotificationsEventuallyDeliver ==
    [](notifyQueued ~> ~notifyQueued)

====
