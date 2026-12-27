import CairoVM.Memory.Relocation

open CairoVM CairoVM.Relocation

private def number (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError "invalid natural")
  return n

def main : IO Unit := do
  let input ← IO.getStdin
  let sizes ← ((← input.getLine).trim.splitOn " ").mapM number
  let .ok layout := Layout.fromSizes sizes | throw (IO.userError "bad layout")
  let mut count := 0
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let [kind, seg, off, key] := line.trim.splitOn " "
      | throw (IO.userError "bad correspondence record")
    let a : Address := ⟨Int.ofNat (← number seg), ← number off⟩
    let relocated ← match kind with
      | "p" => pure (layout.pointer a)
      | "c" => pure (layout.cell a)
      | _ => throw (IO.userError "bad kind")
    unless relocated.map Fin.val == some (← number key) do
      throw (IO.userError s!"relocation mismatch at {count}")
    count := count + 1
  unless count > 0 do throw (IO.userError "empty audit")
  IO.println count
