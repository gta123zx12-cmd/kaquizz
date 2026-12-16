"use client";

import { useState, useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { useAuthStore } from "@/stores/auth-store";
import { readApiResponse } from "@/lib/api-response";
import {
    generateQuestionsUntilComplete,
    MAX_GENERATION_ROUNDS,
    type GeneratedQuestion,
    type GenerationProgress,
} from "@/lib/ai/client-generator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select";
import { PageHeading } from "@/components/page-heading";
import {
    Sparkles,
    Loader2,
    Wand2,
    PenLine,
    CheckCircle2,
    XCircle,
    Brain
} from "lucide-react";
import { toast } from "sonner";

const getColorClass = (color: string) => {
    const colors: Record<string, string> = {
        red: "bg-[var(--answer-red)]",
        blue: "bg-[var(--answer-blue)]",
        green: "bg-[var(--answer-green)]",
        yellow: "bg-[var(--answer-yellow)]",
    };
    return colors[color] || colors.red;
};

export default function NewQuizPage() {
    const router = useRouter();
    const { isAuthenticated, isLoading: authLoading, checkAuth } = useAuthStore();
    const [isLoading, setIsLoading] = useState(false);
    const [title, setTitle] = useState("");
    const [description, setDescription] = useState("");
    const [mode, setMode] = useState<"manual" | "ai">("manual");

    // AI Generation States
    const [aiTopic, setAiTopic] = useState("");
    const [aiSourceText, setAiSourceText] = useState("");
    const [aiQuestionCount, setAiQuestionCount] = useState("5");
    const [aiDifficulty, setAiDifficulty] = useState("medium");
    const [isGenerating, setIsGenerating] = useState(false);
    const [generatedQuestions, setGeneratedQuestions] = useState<GeneratedQuestion[]>([]);
    const [generationProgress, setGenerationProgress] = useState<GenerationProgress | null>(null);
    const [generationSeconds, setGenerationSeconds] = useState(0);
    const [showPreview, setShowPreview] = useState(false);

    // Remembers the metadata we wrote ourselves, so a top-up round can correct
    // the question count without overwriting anything the user typed.
    const autoTitle = useRef<string | null>(null);
    const autoDescription = useRef<string | null>(null);
    const thinkingBoxRef = useRef<HTMLDivElement | null>(null);

    // What the user asked for, and how much of it is still missing.
    const aiTargetCount = Math.max(1, Math.min(50, parseInt(aiQuestionCount, 10) || 5));
    const missingQuestionCount = Math.max(0, aiTargetCount - generatedQuestions.length);

    useEffect(() => {
        checkAuth();
    }, [checkAuth]);

    useEffect(() => {
        if (!isGenerating) {
            setGenerationSeconds(0);
            return;
        }
        setGenerationSeconds(0);
        const timer = window.setInterval(() => {
            setGenerationSeconds((seconds) => seconds + 1);
        }, 1000);
        return () => window.clearInterval(timer);
    }, [isGenerating]);

    const thinkingText = generationProgress?.thinking || "";
    useEffect(() => {
        const box = thinkingBoxRef.current;
        if (box) box.scrollTop = box.scrollHeight;
    }, [thinkingText]);

    useEffect(() => {
        if (!authLoading && !isAuthenticated) {
            router.push("/login");
        }
    }, [authLoading, isAuthenticated, router]);

    // Manual creation - just creates quiz and redirects to edit
    const handleManualSubmit = async (e: React.FormEvent) => {
        e.preventDefault();

        if (!title.trim()) {
            toast.error("กรุณากรอกชื่อ Quiz");
            return;
        }

        setIsLoading(true);

        try {
            const res = await fetch("/api/quizzes", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title, description }),
            });

            const data = await readApiResponse<{ id: string }>(res);

            if (data.success && data.data) {
                toast.success("สร้าง Quiz สำเร็จ!");
                router.push(`/quizzes/${data.data.id}/edit`);
            } else {
                toast.error(data.error || "สร้าง Quiz ไม่สำเร็จ");
            }
        } catch {
            toast.error("เกิดข้อผิดพลาด กรุณาลองใหม่");
        } finally {
            setIsLoading(false);
        }
    };

    // AI Generation
    //
    // Runs in rounds. Each round is its own serverless invocation, so hitting
    // the platform's function limit no longer ends the job: the server returns
    // whatever it produced plus what is still missing, and the next round asks
    // for the remainder. Generation only stops once the count is complete (or
    // every model has been tried twice without adding anything).
    const handleGenerateQuestions = async (
        { continueExisting = false }: { continueExisting?: boolean } = {}
    ) => {
        const hasTopic = aiTopic.trim().length > 0;
        const hasSource = aiSourceText.trim().length > 0;
        if (!hasTopic && !hasSource) {
            toast.error("กรุณากรอกหัวข้อ หรือวางเนื้อข้อสอบที่ทำเสร็จแล้ว");
            return;
        }
        if (isGenerating) return;

        const topic = aiTopic.trim();
        const sourceText = aiSourceText.trim();
        const difficulty = aiDifficulty;
        const target = aiTargetCount;
        const existing = continueExisting ? generatedQuestions : [];

        setIsGenerating(true);
        setGeneratedQuestions(existing);
        setShowPreview(existing.length > 0);
        setGenerationProgress({
            done: existing.length,
            target,
            round: 1,
            maxRounds: MAX_GENERATION_ROUNDS,
        });

        try {
            const result = await generateQuestionsUntilComplete({
                topic,
                difficulty,
                target,
                existingQuestions: existing,
                ...(sourceText ? { sourceText } : {}),
                onProgress: setGenerationProgress,
            });

            if (result.questions.length === 0) {
                toast.error(result.error || "สร้างคำถามไม่สำเร็จ", { duration: 8000 });
                return;
            }

            const generatedCount = result.questions.length;
            const difficultyLabels: Record<string, string> = {
                easy: "ง่าย",
                medium: "ปานกลาง",
                hard: "ยาก",
            };
            const difficultyLabel = difficultyLabels[difficulty] || difficulty;

            setGeneratedQuestions(result.questions);
            setShowPreview(true);

            // Fill metadata for the user, but preserve anything they entered.
            const nextTitle = result.title || `แบบทดสอบ ${generatedCount} ข้อ`;
            const nextDescription = result.description ||
                `แบบทดสอบระดับ${difficultyLabel} จำนวน ${generatedCount} ข้อ แบบปรนัย 4 ตัวเลือก`;

            setTitle((current) =>
                !current.trim() || current === autoTitle.current ? nextTitle : current
            );
            setDescription((current) =>
                !current.trim() || current === autoDescription.current ? nextDescription : current
            );
            autoTitle.current = nextTitle;
            autoDescription.current = nextDescription;

            const modelNote = result.models.length > 0
                ? `ใช้โมเดล ${result.models.join(", ")}`
                : "ตรวจสอบและแก้ไขคำถามด้านล่างได้เลยครับ";

            if (result.complete) {
                toast.success(`สร้างคำถามครบ ${generatedCount} ข้อแล้ว!`, {
                    description: `${modelNote} — ตรวจสอบและแก้ไขคำถามด้านล่างได้เลยครับ`,
                });
            } else {
                toast.warning(`ได้คำถาม ${generatedCount}/${target} ข้อ — โมเดลที่เหลือยังไม่ตอบ`, {
                    description:
                        result.error ||
                        "กด \"สร้างเพิ่ม\" เพื่อให้ระบบทำต่อจนครบจำนวนที่เลือกได้",
                    duration: 10000,
                });
            }
        } catch (error) {
            console.error("AI Generation Error:", error);
            toast.error("เกิดข้อผิดพลาดในการเชื่อมต่อ AI");
        } finally {
            setIsGenerating(false);
            setGenerationProgress(null);
        }
    };

    // Create quiz with AI-generated questions
    const handleCreateWithAI = async () => {
        if (generatedQuestions.length === 0) {
            toast.error("กรุณาสร้างคำถามก่อน");
            return;
        }

        const quizTitle = title.trim() || `แบบทดสอบ ${generatedQuestions.length} ข้อ`;
        const quizDescription = description.trim() ||
            `แบบทดสอบปรนัย 4 ตัวเลือก จำนวน ${generatedQuestions.length} ข้อ`;

        setIsLoading(true);

        try {
            // First create the quiz
            const quizRes = await fetch("/api/quizzes", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    title: quizTitle,
                    description: quizDescription
                }),
            });

            const quizData = await readApiResponse<{ id: string }>(quizRes);

            if (!quizData.success || !quizData.data) {
                toast.error(quizData.error || "สร้าง Quiz ไม่สำเร็จ");
                return;
            }

            const quizId = quizData.data.id;

            // Then add all questions
            let addedCount = 0;
            for (let i = 0; i < generatedQuestions.length; i++) {
                const question = generatedQuestions[i];
                try {
                    const qRes = await fetch(`/api/quizzes/${quizId}/questions`, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            questionText: question.questionText,
                            type: "MULTIPLE_CHOICE",
                            timeLimit: question.timeLimit,
                            points: question.points,
                            imageUrl: null,
                            order: i,
                            answers: question.answers,
                        }),
                    });
                    const qData = await readApiResponse(qRes);
                    if (qData.success) {
                        addedCount++;
                    }
                } catch (err) {
                    console.error(`Failed to add question ${i + 1}:`, err);
                }
            }

            toast.success(`สร้าง Quiz พร้อม ${addedCount} คำถามสำเร็จ!`);
            router.push(`/quizzes/${quizId}/edit`);
        } catch {
            toast.error("เกิดข้อผิดพลาด กรุณาลองใหม่");
        } finally {
            setIsLoading(false);
        }
    };

    if (authLoading && !isAuthenticated) {
        return (
            <div className="grid place-items-center py-24">
                <div className="grid place-items-center gap-3 border-[3px] border-line bg-paper px-10 py-12 shadow-hard">
                    <Loader2 className="size-8 animate-spin text-arcade" />
                    <p className="kq-pixel text-[9px] text-ink">LOADING...</p>
                </div>
            </div>
        );
    }

    return (
        <div className="mx-auto w-full max-w-4xl">
            <PageHeading
                overline="02 / NEW QUIZ"
                title="สร้าง Quiz ใหม่"
                description="เลือกวิธีสร้าง Quiz ของคุณ — พิมพ์เองทั้งหมด หรือให้ AI ช่วยร่างให้ก่อนนำไปปรับต่อ"
            />

            <div className="kq-card p-5 sm:p-8">
                <Tabs value={mode} onValueChange={(v) => setMode(v as "manual" | "ai")} className="w-full">
                    <TabsList className="grid w-full grid-cols-2">
                        <TabsTrigger value="manual" className="flex items-center gap-2">
                            <PenLine className="size-4" />
                            พิมพ์เอง
                        </TabsTrigger>
                        <TabsTrigger value="ai" className="flex items-center gap-2">
                            <Wand2 className="size-4" />
                            ให้ AI ช่วยร่าง
                        </TabsTrigger>
                    </TabsList>

                    {/* Manual Creation Tab */}
                    <TabsContent value="manual">
                        <form onSubmit={handleManualSubmit} className="grid gap-6">
                            <div>
                                <label htmlFor="title" className="kq-label">ชื่อ Quiz *</label>
                                <input
                                    id="title"
                                    placeholder="เช่น ทดสอบความรู้ภาษาไทย"
                                    value={title}
                                    onChange={(e) => setTitle(e.target.value)}
                                    disabled={isLoading}
                                    className="kq-input"
                                    maxLength={100}
                                />
                                <p className="mt-1 text-right text-xs font-bold text-muted-foreground">
                                    {title.length}/100
                                </p>
                            </div>

                            <div>
                                <label htmlFor="description" className="kq-label">
                                    คำอธิบาย (ไม่บังคับ)
                                </label>
                                <textarea
                                    id="description"
                                    placeholder="อธิบายเกี่ยวกับ Quiz ของคุณ..."
                                    value={description}
                                    onChange={(e) => setDescription(e.target.value)}
                                    disabled={isLoading}
                                    rows={4}
                                    maxLength={500}
                                    className="kq-textarea"
                                />
                                <p className="mt-1 text-right text-xs font-bold text-muted-foreground">
                                    {description.length}/500
                                </p>
                            </div>

                            <div className="flex flex-col gap-3 sm:flex-row">
                                <button
                                    type="button"
                                    onClick={() => router.back()}
                                    disabled={isLoading}
                                    className="kq-btn kq-btn-paper flex-1"
                                >
                                    ยกเลิก
                                </button>
                                <button
                                    type="submit"
                                    disabled={isLoading || !title.trim()}
                                    className="kq-btn kq-btn-yellow flex-1"
                                >
                                    {isLoading ? (
                                        <>
                                            <Loader2 className="size-4 animate-spin" />
                                            กำลังสร้าง...
                                        </>
                                    ) : (
                                        "สร้าง Quiz"
                                    )}
                                </button>
                            </div>
                        </form>
                    </TabsContent>

                    {/* AI Creation Tab */}
                    <TabsContent value="ai">
                        <div className="grid gap-6">
                            {/* AI Settings */}
                            <div className="border-[3px] border-line bg-cream p-5 shadow-hard-sm">
                                <div className="mb-5 flex items-center gap-3">
                                    <span className="kq-stat-icon">
                                        <Brain className="size-5" strokeWidth={2.5} />
                                    </span>
                                    <h3 className="text-lg font-bold text-ink">ตั้งค่าการสร้างด้วย AI</h3>
                                </div>

                                <div className="grid gap-4">
                                    <div>
                                        <label htmlFor="aiTopic" className="kq-label">
                                            หัวข้อที่ต้องการสร้างคำถาม {aiSourceText.trim() ? "(ไม่บังคับเมื่อวางเนื้อข้อสอบแล้ว)" : "*"}
                                        </label>
                                        <textarea
                                            id="aiTopic"
                                            placeholder="เช่น ประวัติศาสตร์ไทยสมัยสุโขทัย, วิทยาศาสตร์เรื่องระบบสุริยะ... หรือวางข้อสอบที่ทำเสร็จแล้วในช่องด้านล่างแทนก็ได้"
                                            value={aiTopic}
                                            onChange={(e) => setAiTopic(e.target.value)}
                                            disabled={isGenerating || isLoading}
                                            rows={3}
                                            className="kq-textarea resize-none"
                                        />
                                    </div>

                                    <div>
                                        <label htmlFor="aiSourceText" className="kq-label">
                                            วางเนื้อข้อสอบ / เอกสารต้นฉบับ (ไม่บังคับ — AI จะเอาไปใช้เลย)
                                        </label>
                                        <textarea
                                            id="aiSourceText"
                                            placeholder="วางข้อสอบที่ทำเสร็จแล้ว หรือเนื้อเอกสารทั้งก้อนที่นี่ เช่น ข้อ 1. ... ก. ... ข. ... ค. ... ง. ... เฉลย: ... AI จะแปลงเป็นคำถาม 4 ตัวเลือกพร้อมเฉลยให้"
                                            value={aiSourceText}
                                            onChange={(e) => setAiSourceText(e.target.value.slice(0, 12000))}
                                            disabled={isGenerating || isLoading}
                                            rows={6}
                                            className="kq-textarea"
                                        />
                                        <p className="mt-1 flex items-center justify-between text-xs font-bold text-muted-foreground">
                                            <span>ถ้าใส่ช่องนี้ AI จะออกข้อสอบจากเนื้อหานี้โดยตรง ไม่แต่งเรื่องใหม่</span>
                                            <span>{aiSourceText.length}/12000</span>
                                        </p>
                                    </div>

                                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                                        <div>
                                            <span className="kq-label">จำนวนคำถาม</span>
                                            <Select value={aiQuestionCount} onValueChange={setAiQuestionCount} disabled={isGenerating || isLoading}>
                                                <SelectTrigger className="w-full">
                                                    <SelectValue />
                                                </SelectTrigger>
                                                <SelectContent>
                                                    {[3, 5, 10, 15, 20].map((n) => (
                                                        <SelectItem key={n} value={n.toString()}>{n} ข้อ</SelectItem>
                                                    ))}
                                                </SelectContent>
                                            </Select>
                                        </div>

                                        <div>
                                            <span className="kq-label">ระดับความยาก</span>
                                            <Select value={aiDifficulty} onValueChange={setAiDifficulty} disabled={isGenerating || isLoading}>
                                                <SelectTrigger className="w-full">
                                                    <SelectValue />
                                                </SelectTrigger>
                                                <SelectContent>
                                                    <SelectItem value="easy">ง่าย</SelectItem>
                                                    <SelectItem value="medium">ปานกลาง</SelectItem>
                                                    <SelectItem value="hard">ยาก</SelectItem>
                                                </SelectContent>
                                            </Select>
                                        </div>
                                    </div>

                                    {isGenerating && (
                                        <div className="animate-bounce-in grid gap-2" aria-live="polite">
                                            <p className="flex items-center justify-center gap-2 text-sm font-bold text-ink">
                                                <Loader2 className="size-4 animate-spin" />
                                                กำลังสร้างคำถาม... ได้แล้ว {generationProgress?.done ?? 0}/{aiTargetCount} ข้อ
                                                {generationProgress && generationProgress.round > 1
                                                    ? ` (รอบ ${generationProgress.round})`
                                                    : ""}
                                            </p>
                                            <div
                                                className="relative h-3 w-full overflow-hidden border-[3px] border-line bg-paper"
                                                role="progressbar"
                                                aria-label={`กำลังสร้างคำถาม ${aiTargetCount} ข้อ`}
                                                aria-valuemin={0}
                                                aria-valuemax={aiTargetCount}
                                                aria-valuenow={generationProgress?.done ?? 0}
                                            >
                                                <div
                                                    className="absolute inset-y-0 left-0 bg-candy transition-all duration-500"
                                                    style={{
                                                        width: `${Math.min(
                                                            100,
                                                            Math.round(((generationProgress?.done ?? 0) / aiTargetCount) * 100)
                                                        )}%`,
                                                    }}
                                                />
                                            </div>
                                            <p className="text-center text-xs font-semibold text-muted-foreground">
                                                ระบบสร้างเป็นชุดย่อยและอัปเดตจำนวนข้อที่เสร็จแล้ว
                                                พร้อมลองโมเดลและ Provider สำรองให้อัตโนมัติจนครบจำนวน
                                            </p>

                                            <div className="rounded-xl border-[3px] border-line bg-paper/90 p-3 text-left shadow-[4px_4px_0_var(--line)]">
                                                <div className="flex items-center justify-between gap-2 text-xs font-bold text-ink">
                                                    <span className="flex items-center gap-1.5">
                                                        <Brain className="size-4 animate-pulse" />
                                                        กำลังคิด... {generationSeconds} วินาที
                                                    </span>
                                                    {generationProgress?.model && (
                                                        <span className="truncate text-[11px] font-semibold text-muted-foreground">
                                                            {generationProgress.model}
                                                        </span>
                                                    )}
                                                </div>
                                                <p className="mt-1 text-xs font-semibold text-muted-foreground">
                                                    {generationProgress?.status || "กำลังเตรียมเริ่มสร้างคำถาม..."}
                                                </p>
                                                {thinkingText ? (
                                                    <div
                                                        ref={thinkingBoxRef}
                                                        className="mt-2 max-h-40 overflow-y-auto rounded-lg border-2 border-line/50 bg-paper p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-words text-ink/80"
                                                    >
                                                        {thinkingText}
                                                    </div>
                                                ) : (
                                                    <p className="mt-2 text-[11px] font-medium italic text-muted-foreground">
                                                        โมเดลนี้ไม่ได้ส่งข้อความการคิดมา แต่กำลังทำงานอยู่...
                                                    </p>
                                                )}
                                            </div>
                                        </div>
                                    )}

                                    <button
                                        type="button"
                                        onClick={() => handleGenerateQuestions()}
                                        disabled={isGenerating || (!aiTopic.trim() && !aiSourceText.trim())}
                                        className="kq-btn kq-btn-purple kq-btn-block kq-btn-lg"
                                    >
                                        {isGenerating ? (
                                            <>
                                                <Sparkles className="size-5 animate-pulse" />
                                                กำลังประมวลผล...
                                            </>
                                        ) : (
                                            <>
                                                <Wand2 className="size-5" />
                                                สร้างคำถามด้วย AI
                                            </>
                                        )}
                                    </button>
                                </div>
                            </div>

                            {/* Quiz Title/Description (Optional for AI) */}
                            {showPreview && (
                                <div className="grid gap-4">
                                    <div>
                                        <label htmlFor="aiTitle" className="kq-label">
                                            ชื่อ Quiz (AI สร้างให้ แก้ไขได้)
                                        </label>
                                        <input
                                            id="aiTitle"
                                            placeholder="AI จะสร้างชื่อ Quiz ให้"
                                            value={title}
                                            onChange={(e) => setTitle(e.target.value)}
                                            disabled={isLoading}
                                            className="kq-input"
                                            maxLength={100}
                                        />
                                    </div>
                                    <div>
                                        <label htmlFor="aiDescription" className="kq-label">
                                            คำอธิบาย (ไม่บังคับ)
                                        </label>
                                        <textarea
                                            id="aiDescription"
                                            placeholder="AI จะสร้างคำอธิบายเนื้อหาให้"
                                            value={description}
                                            onChange={(e) => setDescription(e.target.value)}
                                            disabled={isLoading}
                                            rows={2}
                                            maxLength={500}
                                            className="kq-textarea"
                                        />
                                    </div>
                                </div>
                            )}

                            {/* Preview Generated Questions */}
                            {showPreview && generatedQuestions.length > 0 && (
                                <div className="grid gap-4">
                                    <div className="flex flex-wrap items-center justify-between gap-3">
                                        <h3 className="flex items-center gap-3 text-lg font-bold text-ink">
                                            <span className="kq-stat-icon">
                                                <CheckCircle2 className="size-5" strokeWidth={2.5} />
                                            </span>
                                            ตัวอย่างคำถามที่สร้าง ({generatedQuestions.length}
                                            {missingQuestionCount > 0 ? `/${aiTargetCount}` : ""} ข้อ)
                                        </h3>
                                        <div className="flex flex-wrap gap-2">
                                            {missingQuestionCount > 0 && (
                                                <button
                                                    type="button"
                                                    onClick={() => handleGenerateQuestions({ continueExisting: true })}
                                                    disabled={isGenerating || isLoading}
                                                    className="kq-btn kq-btn-sm kq-btn-purple"
                                                >
                                                    <Wand2 className="size-4" />
                                                    สร้างเพิ่มอีก {missingQuestionCount} ข้อ
                                                </button>
                                            )}
                                            <button
                                                type="button"
                                                onClick={() => handleGenerateQuestions()}
                                                disabled={isGenerating || isLoading}
                                                className="kq-btn kq-btn-sm kq-btn-paper"
                                            >
                                                <Wand2 className="size-4" />
                                                สร้างใหม่
                                            </button>
                                        </div>
                                    </div>

                                    <div className="kq-scroll max-h-96 space-y-3 pr-2">
                                        {generatedQuestions.map((q, index) => (
                                            <div key={index} className="kq-card-flat p-4">
                                                <div className="flex items-start gap-3">
                                                    <span className="kq-rank">
                                                        {String(index + 1).padStart(2, "0")}
                                                    </span>
                                                    <div className="min-w-0 flex-1">
                                                        <p className="font-bold text-ink">{q.questionText}</p>
                                                        <div className="mt-3 grid gap-2 sm:grid-cols-2">
                                                            {q.answers.map((a, i) => (
                                                                <div
                                                                    key={i}
                                                                    className={`flex items-center gap-2 border-[3px] border-line px-2.5 py-2 text-sm font-bold text-[var(--on-arcade)] shadow-hard-sm ${getColorClass(a.color)}`}
                                                                >
                                                                    {a.isCorrect ? (
                                                                        <CheckCircle2 className="size-4 shrink-0" />
                                                                    ) : (
                                                                        <XCircle className="size-4 shrink-0 opacity-60" />
                                                                    )}
                                                                    <span className="truncate">{a.answerText}</span>
                                                                </div>
                                                            ))}
                                                        </div>
                                                    </div>
                                                </div>
                                            </div>
                                        ))}
                                    </div>

                                    {/* Create Button */}
                                    <hr className="kq-divider" />
                                    <div className="flex flex-col gap-3 pb-1 sm:flex-row">
                                        <button
                                            type="button"
                                            onClick={() => {
                                                setShowPreview(false);
                                                setGeneratedQuestions([]);
                                            }}
                                            disabled={isLoading || isGenerating}
                                            className="kq-btn kq-btn-paper flex-1"
                                        >
                                            ยกเลิก
                                        </button>
                                        <button
                                            type="button"
                                            onClick={handleCreateWithAI}
                                            disabled={isLoading || isGenerating}
                                            className="kq-btn kq-btn-yellow flex-1"
                                        >
                                            {isLoading ? (
                                                <>
                                                    <Loader2 className="size-4 animate-spin" />
                                                    กำลังสร้าง...
                                                </>
                                            ) : (
                                                <>
                                                    <Sparkles className="size-4" />
                                                    สร้าง Quiz พร้อมคำถามทั้งหมด
                                                </>
                                            )}
                                        </button>
                                    </div>
                                </div>
                            )}
                        </div>
                    </TabsContent>
                </Tabs>
            </div>
        </div>
    );
}
