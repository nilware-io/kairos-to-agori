// In-page guide: what KAIROS is, how the pipeline works, every setting and every debug tap. MIT license.
import { Box, Card, CardContent, Divider, Link, Stack, Table, TableBody, TableCell, TableHead, TableRow, Typography } from "@mui/material";
import type { Kind, TapInfo } from "./types.ts";
import { L, pick } from "./i18n.ts";

function Sec({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Card variant="outlined"><CardContent>
      <Typography variant="h6" gutterBottom>{title}</Typography>
      <Stack spacing={1} sx={{ "& p": { m: 0 } }}>{children}</Stack>
    </CardContent></Card>
  );
}
const P = ({ children }: { children: React.ReactNode }) => <Typography variant="body2" component="p">{children}</Typography>;

// a function, not a constant, so that the rows follow the current language
const SETTINGS = (): [string, string, string][] => [
  [L("Μοντέλο", "Model"), "to-agori-r6-pre3", L("to-agori-r6-pre3-t2: όπως το pre3-t, με μεγαλύτερη προεκπαίδευση σε κείμενο και πιο αργή μάθηση του νου. to-agori-r6-pre3-t: όπως το pre3, με τον νου πρώτα προεκπαιδευμένο σε ελληνικό κείμενο. to-agori-r6-pre3: ο νους σε 7× περισσότερους διαλόγους (386 νέοι καθημερινοί διάλογοι, κριμένοι από γλωσσικό μοντέλο), με το αυτί του pre2. to-agori-r6-pre2: το αυτί μαθαίνει και ελληνικά και πιάνει τις νότες ανά καρέ· ο νους εκπαιδευμένος σε διαλόγους με τη φωνή πάνω από τον θόρυβο, με τη φωνή του αγοριού και με μουσική. to-agori-r6-pre1: ο νους εκπαιδευμένος σε διαλόγους πάνω στο αυτί του r6 και στη φωνή του canvas3· η άνω τελεία · σημαίνει σιωπή (μία ανά 0,5 s). to-agori-r6-pre0: προεπισκόπηση του r6, με το νέο αυτί (ελληνικά, αγγλικά, μουσική ♩ ♪ ♫ ♬) και τον νου πάνω στη φωνή του canvas3· ο νους ακόμα δεν οδηγεί τη φωνή. canvas5: ο καμβάς του canvas3 + φωνητικό μυαλό (δες παρακάτω). canvas3: καμβάς με χρόνο, καρέ 40 ms. canvas2: ο καμβάς μετά από fine-tune σε παιδικούς διαλόγους. canvas1: ο βασικός καμβάς. poc1: το παλιό RQ-Transformer (μόνο WASM). canvas3/5 τρέχουν μόνο σε WebGPU.",
    "to-agori-r6-pre3-t2: like pre3-t, with a longer text pretraining and a slower mind learning rate. to-agori-r6-pre3-t: like pre3, with the mind first pretrained on Greek text. to-agori-r6-pre3: the mind on 7× more dialogs (386 new everyday dialogs, judged by a language model), with the pre2 ear. to-agori-r6-pre2: the ear also learns Greek and catches notes per frame; the mind trained on dialogs with the voice above the noise, the boy's own voice and music. to-agori-r6-pre1: the mind trained on dialogs on the r6 ear and the canvas3 voice; the άνω τελεία · means silence (one per 0.5 s). to-agori-r6-pre0: an r6 preview, with the new ear (Greek, English, music ♩ ♪ ♫ ♬) and the mind on the canvas3 voice; the mind does not drive the voice yet. canvas5: the canvas3 canvas + a phonetic mind (see below). canvas3: canvas with time, 40 ms frames. canvas2: the canvas after fine-tuning on child dialogs. canvas1: the base canvas. poc1: the old RQ-Transformer (WASM only). canvas3/5 run only on WebGPU.")],
  ["Backend", L("WebGPU αν υπάρχει", "WebGPU if available"), L("WebGPU: όλα στην κάρτα γραφικών (γρήγορο). WASM: στον επεξεργαστή, για συσκευές χωρίς WebGPU.",
    "WebGPU: everything on the graphics card (fast). WASM: on the CPU, for devices without WebGPU.")],
  [L("κατώφλι πύλης", "gate threshold"), "0.01 (canvas5), 0.4 (canvas2/3)", L("Πόσο σίγουρο πρέπει να είναι ότι «θέλει να μιλήσει» για να βγει φωνή. Χαμηλό = μιλά πιο εύκολα αλλά διακόπτει πιο συχνά.",
    "How sure it must be that it “wants to speak” before any voice comes out. Low = speaks more readily but interrupts more often.")],
  [L("ποινή blank (CTC)", "blank penalty (CTC)"), "4 (canvas5)", L("Πόσο εύκολα η αντίληψη «ακούει» ένα σύμβολο αντί για τίποτα (blank). Η αντίληψη του canvas5 είναι ακόμα αδύναμη: με 0 δεν ακούει σχεδόν τίποτα, με μεγάλες τιμές ακούει θόρυβο.",
    "How readily perception “hears” a symbol instead of nothing (blank). canvas5's perception is still weak: at 0 it hears almost nothing, at high values it hears noise.")],
  [L("κατώφλι σκέψης", "thought threshold"), "0 (canvas5)", L("Logit της πύλης εξόδου του καμβά ΕΑΥΤΟΥ πάνω από το οποίο μια σκέψη «στέλνεται» στο μυαλό (και στον ακουστικό φλοιό μέσω του readout). Το 0 είναι το εκπαιδευμένο σημείο· πιο χαμηλά = περισσότερες σκέψεις.",
    "The logit of the SELF canvas's output gate above which a thought is “sent” to the mind (and to the auditory cortex via the readout). 0 is the trained operating point; lower = more thoughts.")],
  ["temp c0", "0.8", L("Θερμοκρασία του σημασιολογικού κωδικού: πιο ψηλά = πιο ποικίλο/τολμηρό, πιο χαμηλά = πιο προβλέψιμο.",
    "Temperature of the semantic code: higher = more varied/bold, lower = more predictable.")],
  ["temp acoustic", "0.7", L("Θερμοκρασία των 11 ακουστικών κωδικών (χροιά, λεπτομέρεια ήχου).",
    "Temperature of the 11 acoustic codes (timbre, sound detail).")],
  ["mic gain", "0 dB", L("Ενίσχυση του μικροφώνου πριν τον encoder.", "Microphone gain before the encoder.")],
  ["noise gate", "off", L("Κάτω από αυτή τη στάθμη το μικρόφωνο θεωρείται σιωπή (για θορυβώδη δωμάτια).",
    "Below this level the microphone counts as silence (for noisy rooms).")],
  [L("ένταση εξόδου", "output volume"), "100%", L("Ένταση της φωνής του αγοριού.", "Volume of the boy's voice.")],
  ["echo cancellation", L("ναι", "on"), L("Ακύρωση ηχούς του browser: απαραίτητη με ηχεία, για να μην ακούει τον εαυτό του ως χρήστη.",
    "The browser's echo cancellation: required with speakers, so it doesn't hear itself as the user.")],
  [L("Γλώσσα", "Language"), L("αυτόματα", "automatic"), L("Ελληνικά ή English (US). «Αυτόματα» ακολουθεί τη γλώσσα του browser· αν δεν υποστηρίζεται, ελληνικά. Επιλογή και πάνω δεξιά (🌐) ή με ?lang=en στο URL.",
    "Greek or English (US). “Automatic” follows the browser's language; if it is not supported, Greek. Also top right (🌐) or ?lang=en in the URL.")],
  [L("αποθήκευση μοντέλου", "model storage"), L("ερώτηση στη λήψη", "asked on download"), L("Τα βάρη μένουν στη συσκευή μόνο αν το επιλέξεις (τα ονόματα αρχείων έχουν το sha256 τους, ελέγχονται μετά τη λήψη). «Διαγραφή» ελευθερώνει τον χώρο· την επόμενη φορά θα ζητηθεί ξανά λήψη.",
    "The weights stay on the device only if you choose so (file names carry their sha256 and are verified after download). “Delete” frees the space; the next visit will ask to download again.")],
  [L("Επαναφορά", "Reset"), "–", L("Σβήνει ό,τι έχει μάθει το αγόρι σε αυτή τη συσκευή (για τους μελλοντικούς κύκλους LoRA του kairos) και γυρίζει στο βασικό μοντέλο. Τα βάρη μένουν.",
    "Erases what the boy has learned on this device (for the future kairos LoRA cycles) and returns to the base model. The weights stay.")],
  [L("ανάγνωση taps", "tap reading"), L("κάθε καρέ", "every frame"), L("Στο «Εσωτερικά»: πόσο συχνά διαβάζονται τα ανοιχτά taps.",
    "In “Internals”: how often the active taps are read.")],
];

export function Docs({ lists }: { lists: Partial<Record<Kind, TapInfo[]>> }) {
  const all = (["encode", "model", "decode"] as Kind[]).flatMap((k) => (lists[k] ?? []).map((t) => ({ ...t, kind: k })));
  return (
    <Stack spacing={2}>
      <Sec title={L("Τι είναι το αγόρι (έργο ΚΑΙΡΟΣ)", "What the boy is (project KAIROS)")}>
        {L(<>
          <P>Ένα μικρό μοντέλο φωνής για τα ελληνικά που <b>ακούει και μιλάει ταυτόχρονα</b> (full-duplex), όπως ένα παιδί σε
            κουβέντα: δεν περιμένει να τελειώσεις, αποφασίζει κάθε 80 ms (canvas3/5: κάθε 40 ms) αν θα μιλήσει. Δουλεύει μόνο με ήχο, χωρίς κείμενο
            ενδιάμεσα, και τρέχει ολόκληρο μέσα στον browser σου: τίποτα δεν στέλνεται σε server.</P>
          <P>Είναι ερευνητικό πρωτότυπο (24.6M παράμετροι ο καμβάς, 58M με το μυαλό του canvas5, μερικές ώρες εκπαίδευσης):
            μιλά σαν μικρό παιδί, συχνά με «μπαμπαλίσματα» και λέξεις μέσα σε αυτά.</P>
        </>, <>
          <P>A small voice model for Greek that <b>listens and speaks at the same time</b> (full-duplex), like a child in a
            conversation: it doesn't wait for you to finish, it decides every 80 ms (canvas3/5: every 40 ms) whether to speak. It works with audio only, with no text
            in between, and runs entirely inside your browser: nothing is sent to a server.</P>
          <P>It is a research prototype (24.6M parameters for the canvas, 58M with the canvas5 mind, a few hours of training):
            it talks like a small child, often babbling, with words mixed in.</P>
        </>)}
      </Sec>
      <Sec title={L("Πώς το χρησιμοποιείς", "How to use it")}>
        {L(<>
          <P>1. Πάτα <b>Λήψη μοντέλου</b> (μερικές εκατοντάδες MB· τίποτα δεν κατεβαίνει χωρίς να το ζητήσεις). Διάλεξε <b>Αποθήκευση</b> για να μείνει στη συσκευή και να ανοίγει αμέσως, και χωρίς δίκτυο, την επόμενη φορά, ή <b>Μόνο τώρα</b>.</P>
          <P>2. <b>Έναρξη</b> και μίλα: πες μια σύντομη ιστορία, σταμάτα, κάνε ερωτήσεις. Με ηχεία άφησε την ακύρωση ηχούς ανοιχτή· με ακουστικά είναι καλύτερα κλειστή.</P>
          <P>3. <b>Δείγμα</b>: παίζει μια ηχογραφημένη φωνή χρήστη αντί για το μικρόφωνο (για δοκιμή χωρίς να μιλάς).</P>
          <P>4. <b>Speed</b>: μετρά πόσα ms θέλει κάθε στάδιο ανά καρέ. Για πραγματικό χρόνο όλα πρέπει να είναι κάτω από ένα καρέ (80 ms, ή 40 ms για canvas3/5).</P>
          <P>Χρειάζεται https (για μικρόφωνο και WebGPU). Στο iPhone: Safari ή Chrome με iOS 26+. Μπορείς να το εγκαταστήσεις ως εφαρμογή (PWA: «Προσθήκη στην οθόνη αφετηρίας»).</P>
        </>, <>
          <P>1. Press <b>Download model</b> (a few hundred MB; nothing is downloaded unless you ask). Choose <b>Store</b> to keep it on this device so it opens instantly next time, even offline, or <b>Just this time</b>.</P>
          <P>2. <b>Start</b> and talk: tell a short story (in Greek), pause, ask questions. With speakers, leave echo cancellation on; with headphones it is better off.</P>
          <P>3. <b>Sample</b>: plays a recorded user voice instead of the microphone (to test without speaking).</P>
          <P>4. <b>Speed</b>: measures how many ms each stage needs per frame. For real time, all of them must stay under one frame (80 ms, or 40 ms for canvas3/5).</P>
          <P>Requires https (for the microphone and WebGPU). On iPhone: Safari or Chrome on iOS 26+. You can install it as an app (PWA: "Add to Home Screen").</P>
        </>)}
      </Sec>
      <Sec title={L("Το κύκλωμα", "The pipeline")}>
        <Box component="pre" sx={{ fontSize: 12, overflowX: "auto", m: 0 }}>{L(`μικρόφωνο ─► AudioWorklet ─► [encode worker] Mimi encoder ─► 12 κωδικοί / 80 ms
                                         │
                       [model worker] καμβάς ◄──── κωδικοί χρήστη + ό,τι είπε το ίδιο
                                         │
                       [decode worker] Mimi decoder ─► AudioWorklet ─► ηχεία`,
`microphone ─► AudioWorklet ─► [encode worker] Mimi encoder ─► 12 codes / 80 ms
                                          │
                        [model worker] canvas ◄──── user codes + whatever it said itself
                                          │
                        [decode worker] Mimi decoder ─► AudioWorklet ─► speakers`)}</Box>
        {L(<>
          <P><b>Mimi</b> (Kyutai): νευρωνικός codec που κάνει κάθε 80 ms ήχου 12 κωδικούς (1 σημασιολογικό + 11 ακουστικούς) και αντίστροφα.
            Ο encoder είναι SEANet (συνελίξεις, υποδειγματοληψία ×960) + transformer + κβάντιση RVQ.</P>
          <P><b>Καμβάς</b>: σε κάθε καρέ ο χρονικός transformer (8 στρώματα, μνήμη 82 s) διαβάζει τι είπες και τι είπε. Κρατά έναν
            «καμβά του μέλλοντος»: slots που καλύπτουν τα επόμενα δευτερόλεπτα (κοντινά μικρά, μακρινά μεγάλα). Κάθε slot έχει μια
            πρόβλεψη για σένα και για τον εαυτό του. Ο καμβάς καθαρίζει από θόρυβο κάθε καρέ (diffusion) και περνά στο επόμενο.</P>
          <P><b>Πύλη</b>: από το «τώρα» slot αποφασίζει αν θα μιλήσει. Αν ναι, ένας μικρός transformer βάθους βγάζει τους 12 κωδικούς ένα-ένα.
            Αλλιώς βγαίνει σιωπή. <b>Έκπληξη</b>: πόσο απείχε αυτό που είπες από ό,τι περίμενε.</P>
          <P>Τα τρία στάδια τρέχουν σε ξεχωριστούς Web Workers, συνδεδεμένους απευθείας με MessagePorts· η σελίδα βλέπει μόνο στατιστικά.</P>
        </>, <>
          <P><b>Mimi</b> (Kyutai): a neural codec that turns every 80 ms of audio into 12 codes (1 semantic + 11 acoustic) and back.
            The encoder is SEANet (convolutions, ×960 downsampling) + transformer + RVQ quantization.</P>
          <P><b>Canvas</b>: every frame, the temporal transformer (8 layers, 82 s of memory) reads what you said and what it said. It keeps a
            “canvas of the future”: slots covering the next few seconds (small ones near, large ones far). Each slot holds a
            prediction for you and for itself. Every frame the canvas is denoised (diffusion) and carried over to the next.</P>
          <P><b>Gate</b>: from the “now” slot it decides whether to speak. If so, a small depth transformer produces the 12 codes one by one.
            Otherwise it outputs silence. <b>Surprise</b>: how far what you said was from what it expected.</P>
          <P>The three stages run in separate Web Workers, connected directly via MessagePorts; the page sees only statistics.</P>
        </>)}
      </Sec>
      <Sec title={L("canvas5: το φωνητικό μυαλό", "canvas5: the phonetic mind")}>
        <Box component="pre" sx={{ fontSize: 12, overflowX: "auto", m: 0 }}>{L(`ακουστικός φλοιός (canvas3) ──► αντίληψη (CTC: φωνήματα, γράμματα, στίξη) ──► γεγονότα «ακούω τον άλλο / τον εαυτό μου»
        ▲                                                                              │
        │ to_cortex(readout)                                                           ▼
   readout (ένα query στο τώρα) ◄──── κορμός Υ6Φ (10 × 384, RoPE θέσης + χρόνου) ◄── γεγονότα «σκέφτομαι» (πύλη εξόδου)
                                              │                                           ▲
                                              └──► καμβάδες σκέψης ΑΛΛΟΣ / ΕΓΩ (16 μελλοντικά tokens, masked diffusion) ┘`,
`auditory cortex (canvas3) ──► perception (CTC: phonemes, letters, punctuation) ──► events "I hear the other / myself"
        ▲                                                                            │
        │ to_cortex(readout)                                                         ▼
   readout (one query at now) ◄──── Υ6Φ trunk (10 × 384, position + time RoPE) ◄── "I think" events (output gate)
                                              │                                          ▲
                                              └──► thought canvases OTHER / SELF (16 future tokens, masked diffusion) ┘`)}</Box>
        {L(<>
          <P><b>Αντίληψη</b>: από τις κωδικοποιήσεις καρέ του φλοιού, ένας μικρός causal transformer ανά κανάλι βγάζει πιθανότητες για τα
            37 φωνήματα του kairos (αρχή / μέσα λέξης) και για όλα τα ελληνικά γράμματα και σημεία στίξης. Ένα online greedy CTC τα κάνει
            γεγονότα με χρόνο (αρχή, τέλος).</P>
          <P><b>Μυαλό</b>: ο κορμός του kairos Υ6Φ, προεκπαιδευμένος σε 435 ώρες φωνημάτων LibriSpeech με πραγματικές διάρκειες και σιωπές,
            χωρίς κοχλία: η είσοδός του είναι τα γεγονότα που έδωσε το ακουστικό κέντρο, μέσα από έναν adapter που μεταφράζει τα σύμβολα
            και την κατάσταση της αντίληψης στη γλώσσα του κορμού. Ο χρόνος μπαίνει με RoPE (24 ζεύγη θέσης + 8 χρόνου) και φ(z) εισόδους.</P>
          <P><b>Καμβάδες σκέψης</b>: σε κάθε καρέ, δύο σειρές 16 μελλοντικών tokens (τι θα πει ο άλλος, τι θα πω εγώ) καθαρίζουν με masked
            diffusion από την εκτίμηση του προηγούμενου καρέ. Όταν η πύλη του καμβά ΕΑΥΤΟΥ ανοίγει, το πρώτο token γίνεται γεγονός «σκέψη»
            που ξαναμπαίνει στο μυαλό. Το readout του μυαλού προστίθεται στην είσοδο του φλοιού σε κάθε καρέ.</P>
          <P><b>Κατάσταση</b>: πειραματικό. Εκπαιδεύτηκε σε μόλις 58 διαλόγους· η αντίληψη ακούει κυρίως τα πιο συχνά σύμβολα και ο φλοιός
            μιλά λιγότερο από το canvas3 (γι' αυτό το κατώφλι πύλης είναι 0.01· μόλις αρχίσει να μιλά η πύλη πάει κοντά στο 1). Η κάρτα «Μυαλό» στη Συνομιλία και τα taps{" "}
            <code>perc*</code>, <code>mind.*</code> στα Εσωτερικά δείχνουν τι ακούει, τι περιμένει και τι σκέφτεται.
            Η μηχανή WebGPU βγάζει τα ίδια ακριβώς καρέ, γεγονότα και σκέψεις με την αναφορά Python (200/200 καρέ).</P>
        </>, <>
          <P><b>Perception</b>: from the cortex's per-frame encodings, a small causal transformer per channel outputs probabilities for
            kairos's 37 phonemes (word-initial / word-internal) and for all Greek letters and punctuation marks. An online greedy CTC turns them into
            timed events (start, end).</P>
          <P><b>Mind</b>: the trunk of kairos Υ6Φ, pretrained on 435 hours of LibriSpeech phonemes with real durations and silences,
            without a cochlea: its input is the events produced by the auditory center, through an adapter that translates the symbols
            and the perception state into the trunk's language. Time enters via RoPE (24 position pairs + 8 time pairs) and φ(z) inputs.</P>
          <P><b>Thought canvases</b>: every frame, two rows of 16 future tokens (what the other will say, what I will say) are denoised with masked
            diffusion, starting from the previous frame's estimate. When the SELF canvas's gate opens, the first token becomes a “thought” event
            that is fed back into the mind. The mind's readout is added to the cortex input every frame.</P>
          <P><b>Status</b>: experimental. It was trained on just 58 dialogs; perception mostly hears the most frequent symbols, and the cortex
            speaks less than canvas3 (which is why the gate threshold is 0.01; once it starts speaking, the gate goes close to 1). The “Mind” card in Talk and the taps{" "}
            <code>perc*</code>, <code>mind.*</code> in Internals show what it hears, what it expects and what it is thinking.
            The WebGPU engine produces exactly the same frames, events and thoughts as the Python reference (200/200 frames).</P>
        </>)}
      </Sec>
      <Sec title={L("Ρυθμίσεις (με την προεπιλογή τους)", "Settings (with their defaults)")}>
        <Table size="small"><TableHead><TableRow><TableCell>{L("ρύθμιση", "setting")}</TableCell><TableCell>{L("προεπιλογή", "default")}</TableCell><TableCell>{L("τι κάνει", "what it does")}</TableCell></TableRow></TableHead>
          <TableBody>{SETTINGS().map(([a, b, c]) => <TableRow key={a}><TableCell>{a}</TableCell><TableCell>{b}</TableCell><TableCell>{c}</TableCell></TableRow>)}</TableBody></Table>
        {L(<P>Οι ρυθμίσεις μένουν στον browser. Μπορούν να δοθούν και στο URL, π.χ. <code>?model=canvas1&amp;backend=wasm</code> (χωρίς αποθήκευση).</P>,
           <P>Settings are kept in the browser. They can also be passed in the URL, e.g. <code>?model=canvas1&amp;backend=wasm</code> (not saved).</P>)}
      </Sec>
      <Sec title={L("Εσωτερικά (debug taps)", "Internals (debug taps)")}>
        {L(<>
          <P>Στην καρτέλα <b>Εσωτερικά</b> ανοίγεις σημεία παρακολούθησης στα κρίσιμα σημεία κάθε σταδίου και βλέπεις ζωντανά την κατάσταση:
            κυματομορφές, κωδικούς ανά codebook στον χρόνο, διανύσματα ως κυλιόμενο heatmap (μπλε αρνητικά, κόκκινα θετικά), πίνακες,
            τη γεωμετρία του καμβά.</P>
          <P>Ένα κλειστό tap δεν κοστίζει τίποτα: στη GPU είναι μόνο ένας έλεγχος· δεν αντιγράφεται και δεν διαβάζεται τίποτα. Ένα ανοιχτό
            προσθέτει μια αντιγραφή και ένα readback ανά καρέ (λίγο κόστος· σε κινητό άνοιξε λίγα ή διάβαζε «κάθε 5 καρέ»).
            Υπάρχουν μόνο στο backend WebGPU.</P>
        </>, <>
          <P>In the <b>Internals</b> tab you turn on monitoring points at the key points of each stage and watch the state live:
            waveforms, codes per codebook over time, vectors as a scrolling heatmap (blue negative, red positive), matrices,
            the geometry of the canvas.</P>
          <P>A tap that is off costs nothing: on the GPU it is just one check; nothing is copied or read. One that is on
            adds a copy and a readback per frame (a small cost; on a phone turn on only a few, or read “every 5 frames”).
            Taps exist only in the WebGPU backend.</P>
        </>)}
        {all.length > 0 && <>
          <Divider />
          <Table size="small"><TableHead><TableRow><TableCell>tap</TableCell><TableCell>{L("σχήμα", "shape")}</TableCell><TableCell>{L("τι δείχνει", "what it shows")}</TableCell></TableRow></TableHead>
            <TableBody>{all.map((t) => <TableRow key={t.name}><TableCell sx={{ fontFamily: "monospace", whiteSpace: "nowrap" }}>{t.name}</TableCell>
              <TableCell sx={{ whiteSpace: "nowrap" }}>{t.shape.join("×")}</TableCell><TableCell>{pick(t.desc)}</TableCell></TableRow>)}</TableBody></Table>
        </>}
      </Sec>
      <Sec title={L("Telemetry και ιδιωτικότητα", "Telemetry and privacy")}>
        {L(<P>Ο ήχος δεν φεύγει ποτέ από τη συσκευή. Στον dev server στέλνονται μόνο ανώνυμα στατιστικά (ταχύτητα σταδίων, στάθμες, σφάλματα)
             για να διορθώνονται προβλήματα σε κινητά· στη δημόσια σελίδα δεν υπάρχει endpoint και δεν καταγράφεται τίποτα.</P>,
           <P>Audio never leaves the device. Only anonymous statistics (stage speed, levels, errors) are sent to the dev server,
             to fix problems on phones; the public page has no endpoint and nothing is recorded.</P>)}
      </Sec>
      <Sec title={L("Άδειες", "Licenses")}>
        {L(<P>kairos-lite: MIT. Mimi: Kyutai, CC-BY 4.0 (<Link href="https://github.com/kyutai-labs/moshi" target="_blank">moshi</Link>).
             Τα μοντέλα εκπαιδεύτηκαν σε συνθετικούς διαλόγους (κείμενο από LLM, φωνή από TTS).</P>,
           <P>kairos-lite: MIT. Mimi: Kyutai, CC-BY 4.0 (<Link href="https://github.com/kyutai-labs/moshi" target="_blank">moshi</Link>).
             The models were trained on synthetic dialogs (text from an LLM, voice from TTS).</P>)}
      </Sec>
    </Stack>
  );
}
