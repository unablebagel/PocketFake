"# DF-Team-K9ines" 

original and edited photos in /samples/case_XXX

case001-00 are edited using samsung ai eraser.

case003 is an unedited photo to test how well the tool perform against legitimate photos

case004 is edited using gemini ai magic eraser (google photos). gemini ai magic eraser can be detected by gemini (https://support.google.com/gemini/answer/16722517?hl=en&co=GENIE.Platform%3DAndroid), but im not sure if it can identified what was modified.

remember to remove watermark at the bottom if any.

# Instructions
Powershell

python -m genedittrace analyze dataset\case_001\edited.jpg `
  --output output\case_001\analysis

python -m genedittrace compare `
  dataset\case_001\edited.jpg `
  dataset\case_001\original.jpg `
  --report output\case_001\analysis\report.json `
  --output output\case_001\comparison