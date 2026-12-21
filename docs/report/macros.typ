#let heading-font = ("Times New Roman", "SimHei", "Microsoft YaHei", "Heiti SC", "STHeiti")
#let heading-blue = rgb("#2F5EA8")
#let heading-teal = rgb("#0F766E")
#let heading-muted = rgb("#6B7686")

#let kai = ("KaiTi", "Kaiti SC", "STKaiti", "SimSun", "Songti SC", "STSong", "Times New Roman")

#let listen-line(label) = block(above: 0.3em, below: 0.55em, breakable: false)[
  #set par(justify: false, first-line-indent: 0em, leading: 1.15em, spacing: 0.35em)
  #text(font: kai, size: 10pt, fill: rgb("#4A5568"))[#label：]
  #linebreak()
  #line(length: 100%, stroke: 0.55pt + rgb("#8A94A6"))
]
