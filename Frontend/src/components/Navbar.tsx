import { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Wind, Map, BarChart2, Activity, Home, Sun, Moon } from 'lucide-react';

const NAV_ITEMS = [
    { path: '/', icon: Home, label: 'Dashboard' },
    { path: '/predict', icon: Activity, label: 'Predict' },
    { path: '/route', icon: Map, label: 'Route' },
    { path: '/analytics', icon: BarChart2, label: 'Analytics' },
];

export default function Navbar() {
    const { pathname } = useLocation();
    const [isDark, setIsDark] = useState(false);

    useEffect(() => {
        const saved = localStorage.getItem('theme');
        if (saved === 'dark') {
            setIsDark(true);
            document.documentElement.classList.add('dark');
        } else {
            setIsDark(false);
            document.documentElement.classList.remove('dark');
        }
    }, []);

    const toggleTheme = () => {
        const newDark = !isDark;
        setIsDark(newDark);
        if (newDark) {
            document.documentElement.classList.add('dark');
            localStorage.setItem('theme', 'dark');
        } else {
            document.documentElement.classList.remove('dark');
            localStorage.setItem('theme', 'light');
        }
    };

    return (
        <nav className="fixed top-0 left-0 right-0 z-[1000] border-b border-[var(--color-border)] shadow-sm transition-all duration-300"
            style={{
                background: 'var(--glass-nav)',
                backdropFilter: 'blur(16px)',
            }}>
            <div className="flex items-center justify-between max-w-[1400px] mx-auto px-4 md:px-8 h-[72px]">

                {/* Logo & Links container */}
                <div className="flex items-center flex-1 overflow-x-auto gap-4 sm:gap-8 no-scrollbar" style={{ scrollbarWidth: 'none', msOverflowStyle: 'none' }}>
                    {/* Logo */}
                    <Link to="/" className="flex items-center gap-3 flex-shrink-0 hover:opacity-90 transition-opacity" style={{ textDecoration: 'none' }}>
                        <div className="w-10 h-10 rounded-xl flex items-center justify-center shadow-md"
                            style={{ background: 'linear-gradient(135deg, #6366f1, #a78bfa)' }}>
                            <Wind size={22} color="white" />
                        </div>
                        <span className="font-extrabold text-xl leading-none hidden sm:flex flex-col justify-center">
                            <span className="gradient-text tracking-wide">Healthy Routes</span>
                        </span>
                    </Link>

                    {/* Links */}
                    <div className="flex items-center gap-2 sm:gap-3 ml-2 sm:ml-8">
                        {NAV_ITEMS.map(({ path, icon: Icon, label }) => {
                            const active = pathname === path;
                            return (
                                <Link key={path} to={path} style={{ textDecoration: 'none' }} className="flex-shrink-0 group">
                                    <div className="flex items-center gap-2.5 px-3 sm:px-4 py-2 sm:py-2.5 rounded-lg transition-all duration-300"
                                        style={{
                                            background: active ? 'var(--color-accent)' : 'var(--color-surface-2)',
                                            border: `1px solid ${active ? 'var(--color-accent)' : 'var(--color-border)'}`,
                                            color: active ? 'white' : 'var(--color-text)',
                                            boxShadow: active ? '0 4px 12px var(--color-accent-glow)' : 'none',
                                        }}>
                                        <Icon size={18} className={active ? '' : 'group-hover:text-[var(--color-accent)] transition-colors'} />
                                        <span className="text-[0.95rem] font-bold tracking-wide block transition-colors group-hover:text-[var(--color-accent)]">
                                            {label}
                                        </span>
                                    </div>
                                </Link>
                            );
                        })}
                    </div>
                </div>

                {/* Right actions */}
                <div className="flex items-center gap-4 sm:gap-6 ml-4 flex-shrink-0">
                    <button
                        onClick={toggleTheme}
                        aria-label="Toggle Theme"
                        className="w-10 h-10 rounded-full flex items-center justify-center cursor-pointer transition-all hover:scale-105 active:scale-95"
                        style={{
                            background: 'var(--overlay-light)', border: '1px solid var(--color-border)',
                            color: 'var(--color-text)',
                        }}
                    >
                        {isDark ? <Sun size={18} /> : <Moon size={18} />}
                    </button>

                    <div className="hidden xl:flex items-center gap-3 px-4 py-2 rounded-full border border-[var(--color-border)] bg-[var(--overlay-light)]">
                        <div className="flex items-center gap-2">
                            <div className="relative flex items-center justify-center">
                                <div className="absolute w-3 h-3 rounded-full bg-green-500 opacity-20 animate-ping" />
                                <div className="w-2 h-2 rounded-full bg-green-500 shadow-[0_0_8px_#22c55e]" />
                            </div>
                            <span className="text-xs font-medium text-[var(--color-text)]">
                                Live
                            </span>
                        </div>
                        <div className="w-px h-3 bg-[var(--color-border)]" />
                        <span className="text-[0.7rem] text-[var(--color-muted)] font-medium">
                            IITM Network
                        </span>
                    </div>
                </div>
            </div>
        </nav>
    );
}
