// A small (i) icon that shows an explanation on hover or keyboard focus.
export default function InfoTip({ text }) {
  return (
    <span className="infotip" tabIndex={0} aria-label={text}>
      i<span className="infotip-text" role="tooltip">{text}</span>
    </span>
  )
}
