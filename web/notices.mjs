import { readFileSync, writeFileSync } from 'node:fs'

const { packages } = JSON.parse(readFileSync('package-lock.json', 'utf8'))
const notices = Object.entries(packages).filter(([path, pkg]) => path && !pkg.dev).map(([path, pkg]) => {
  const name = path.slice(path.lastIndexOf('node_modules/') + 'node_modules/'.length)
  return name + ' ' + pkg.version + '\n\n' + readFileSync(path + '/LICENSE', 'utf8')
})
writeFileSync('dist/THIRD-PARTY-NOTICES.txt', notices.join('\n\n' + '-'.repeat(68) + '\n\n'))
