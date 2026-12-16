import { readApiResponse } from "@/lib/api-response";
import { dedupeQuestions } from "@/lib/ai/question-dedupe";

/**
 * Drives AI quiz generation from the browser.
 *
 * One HTTP request is bounded by the platform's function limit (Vercel kills a
 * function that outlives `maxDuration`, and the client then receives a
 * plain-text error page instead of JSON). Instead of trying to fit a whole
 * 15-question request into that window, the server answers with as much as it
 * managed and reports what is missing; this module then simply asks again for
 * the remainder, handing back the questions it already has so the model does
 * not repeat them. Generation therefore continues until the count is complete
 * rather than stopping at whatever the first request happened to produce.
 */

export interface GeneratedAnswer {
    answerText: string;
    isCorrect: boolean;
    color: "red" | "blue" | "green" | "yellow";
    order: number;
}

export interface GeneratedQuestion {
    questionText: string;
    answers: GeneratedAnswer[];
    timeLimit: number;
    points: number;
}

export interface GenerationProgress {
    done: number;
    target: number;
    round: number;
    maxRounds: number;
    /** Latest server status while the model chain is being tried. */
    status?: string;
    /** Accumulated reasoning text streamed by the model, if it exposes one. */
    thinking?: string;
    /** Provider/model currently answering. */
    model?: string;
}

export interface GenerationResult {
    questions: GeneratedQuestion[];
    /** True when the AI produced every question that was asked for. */
    complete: boolean;
    rounds: number;
    models: string[];
    title?: string;
    description?: string;
    /** Reason the run stopped short, when it did. */
    error?: string;
}

export const MAX_GENERATION_ROUNDS = 30;

/**
 * Consecutive rounds that add nothing before giving up. Kept above one so a
 * temporary outage of the first provider still gets retried after its cooldown.
 */
const MAX_ROUNDS_WITHOUT_PROGRESS = 3;

/** Safety valve so a slow provider chain cannot keep the page busy forever. */
const TOTAL_TIME_LIMIT_MS = 9 * 60 * 1000;

const MAX_QUESTIONS = 50;

/**
 * Questions requested per HTTP round. Small batches finish inside the per-call
 * timeout even on slow free models, and each response lets the UI show how many
 * questions are already done instead of waiting for the whole target.
 */
const QUESTIONS_PER_ROUND = 5;

const ENDPOINT = "/api/ai/generate-questions";

/** The subset of the API payload this module relies on. */
interface GeneratePayload {
    questions?: GeneratedQuestion[];
    remaining?: number;
    model?: string;
    provider?: string;
    title?: string;
    description?: string;
}

interface StreamEnvelope {
    success?: boolean;
    data?: GeneratePayload;
    error?: string;
}

interface StreamEvent {
    type?: string;
    message?: string;
    delta?: string;
    done?: number;
    provider?: string;
    model?: string;
    payload?: StreamEnvelope;
}

export async function generateQuestionsUntilComplete({
    topic,
    difficulty,
    target,
    existingQuestions = [],
    sourceText,
    onProgress,
}: {
    topic: string;
    difficulty: string;
    target: number;
    /** Questions that already exist, e.g. when the user asks for more. */
    existingQuestions?: GeneratedQuestion[];
    /** Optional pasted exam / source document the AI must base questions on. */
    sourceText?: string;
    onProgress?: (progress: GenerationProgress) => void;
}): Promise<GenerationResult> {
    const goal = Math.min(Math.max(Math.floor(target) || 1, 1), MAX_QUESTIONS);
    let collected = dedupeQuestions([...existingQuestions]).slice(0, goal);

    const startedAt = Date.now();
    const models = new Set<string>();
    const preferredModels: string[] = [];
    let rounds = 0;
    let roundsWithoutProgress = 0;
    let error: string | undefined;
    let generatedTitle: string | undefined;
    let generatedDescription: string | undefined;

    let statusText: string | undefined;
    let thinkingText = "";
    let activeModel: string | undefined;
    let inFlightDone = 0;

    const emitProgress = (doneValue: number) => {
        onProgress?.({
            done: Math.min(goal, Math.max(collected.length, doneValue)),
            target: goal,
            round: rounds,
            maxRounds: MAX_GENERATION_ROUNDS,
            ...(statusText ? { status: statusText } : {}),
            ...(thinkingText ? { thinking: thinkingText } : {}),
            ...(activeModel ? { model: activeModel } : {}),
        });
    };

    while (collected.length < goal && rounds < MAX_GENERATION_ROUNDS) {
        if (Date.now() - startedAt > TOTAL_TIME_LIMIT_MS) {
            error = "ใช้เวลาสร้างนานเกินกำหนด";
            break;
        }

        rounds += 1;
        const roundBase = collected.length;
        inFlightDone = 0;
        thinkingText = "";
        activeModel = undefined;
        statusText = "กำลังเตรียมคำขอไปยัง AI...";
        emitProgress(roundBase);

        let payload: GeneratePayload | null = null;
        let failure: string | undefined;

        try {
            const res = await fetch(ENDPOINT, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    topic,
                    difficulty,
                    count: Math.min(QUESTIONS_PER_ROUND, goal - collected.length),
                    existingQuestions: collected.map((question) => question.questionText),
                    stream: true,
                    ...(preferredModels.length ? { preferredModels } : {}),
                    ...(sourceText?.trim() ? { sourceText: sourceText.trim() } : {}),
                }),
            });

            const contentType = res.headers.get("content-type") || "";
            if (res.ok && contentType.includes("application/x-ndjson") && res.body) {
                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let buffer = "";
                let streamPayload: StreamEnvelope | null = null;
                let gotResult = false;

                const handleEvent = (event: StreamEvent) => {
                    if (!event || typeof event !== "object") return;

                    if (event.type === "status" && typeof event.message === "string") {
                        statusText = event.message;
                        if (event.message.startsWith("กำลังลอง")) {
                            thinkingText = "";
                        }
                        emitProgress(roundBase + inFlightDone);
                    } else if (event.type === "thinking" && typeof event.delta === "string") {
                        thinkingText = (thinkingText + event.delta).slice(-4000);
                        emitProgress(roundBase + inFlightDone);
                    } else if (event.type === "progress") {
                        if (typeof event.done === "number") inFlightDone = event.done;
                        if (typeof event.model === "string") {
                            activeModel = event.provider ? `${event.provider}:${event.model}` : event.model;
                        }
                        emitProgress(roundBase + inFlightDone);
                    } else if (event.type === "result") {
                        streamPayload = event.payload || null;
                        gotResult = true;
                    }
                };

                while (!gotResult) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buffer += decoder.decode(value, { stream: true });

                    let newlineIndex = buffer.indexOf("\n");
                    while (newlineIndex >= 0) {
                        const line = buffer.slice(0, newlineIndex).trim();
                        buffer = buffer.slice(newlineIndex + 1);
                        if (line) {
                            try {
                                handleEvent(JSON.parse(line) as StreamEvent);
                            } catch {
                                // Ignore a malformed streaming line.
                            }
                        }
                        if (gotResult) break;
                        newlineIndex = buffer.indexOf("\n");
                    }
                }

                if (gotResult) {
                    try {
                        await reader.cancel();
                    } catch {
                        // Stream already closed.
                    }
                }

                if (!gotResult || !streamPayload) {
                    failure = "การเชื่อมต่อ AI ขาดหายก่อนได้คำตอบ";
                } else {
                    const envelope = streamPayload as StreamEnvelope;
                    if (envelope.success && envelope.data) {
                        payload = envelope.data;
                    } else {
                        failure = envelope.error || "สร้างคำถามไม่สำเร็จ";
                    }
                }
            } else {
                const data = await readApiResponse<GeneratePayload>(res);
                if (data.success && data.data) {
                    payload = data.data;
                } else {
                    failure = data.error || "สร้างคำถามไม่สำเร็จ";
                }
            }
        } catch (networkError) {
            failure =
                networkError instanceof Error
                    ? networkError.message
                    : "เชื่อมต่อ AI ไม่สำเร็จ";
        }

        if (!payload) {
            error = failure;
            roundsWithoutProgress += 1;
            if (roundsWithoutProgress >= MAX_ROUNDS_WITHOUT_PROGRESS) break;
            continue;
        }

        if (payload.model) {
            models.add(payload.model);
            if (payload.provider) {
                const preferredKey = `${payload.provider}:${payload.model}`;
                const existingIndex = preferredModels.indexOf(preferredKey);
                if (existingIndex >= 0) preferredModels.splice(existingIndex, 1);
                preferredModels.unshift(preferredKey);
                if (preferredModels.length > 3) preferredModels.length = 3;
            }
        }
        generatedTitle ||= payload.title;
        generatedDescription ||= payload.description;

        const before = collected.length;
        if (payload.questions?.length) {
            collected = dedupeQuestions([...collected, ...payload.questions]).slice(0, goal);
        }

        statusText = `ได้แล้ว ${collected.length}/${goal} ข้อ`;
        emitProgress(collected.length);

        if (collected.length === before) {
            roundsWithoutProgress += 1;
            error = `AI ยังสร้างคำถามเพิ่มไม่ได้ (ยังขาดอีก ${goal - before} ข้อ)`;
            if (roundsWithoutProgress >= MAX_ROUNDS_WITHOUT_PROGRESS) break;
            continue;
        }

        roundsWithoutProgress = 0;
        error = undefined;
    }

    return {
        questions: collected,
        complete: collected.length >= goal,
        rounds,
        models: [...models],
        title: generatedTitle,
        description: generatedDescription,
        error,
    };
}
